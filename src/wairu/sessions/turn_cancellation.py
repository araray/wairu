"""Durable stop requests for exact recorded coding turns."""

import asyncio
import sqlite3

from wairu.sessions.conversation_index import conversation_parent
from wairu.sessions.headless_compaction import (
    HEADLESS_COMPACTION_EVENT, HEADLESS_COMPACTION_SKIPPED, INTERACTIVE_COMPACTION_EVENT, INTERACTIVE_COMPACTION_SKIPPED,
)
from wairu.sessions.headless_prompt import HEADLESS_PROMPT_EVENT
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, UninitializedJournal, _is_contention

_BOUNDARIES = """
    SELECT kind,seq FROM events WHERE stream=? AND kind IN
    ('turn.closed','turn.cancelled','archive.requested','turn.archived') ORDER BY seq
"""
PROTECTED_ADMISSIONS = frozenset({
    "attempt.started", "attempt.owner_retry", "attempt.capacity_retry", "attempt.undispatched_retry",
    "attempt.throttled_retry", "attempt.idle_retry",
    "attempt.retry_transport",
    "check.checkpoint", "check.finish", "check.local_fallback", "check.repair_needed", "edit.reminder", "findings.repair_requested",
    "edit.read_recovery.refreshed",
    "effect.started", "feedback.offloaded", "session_hook.started",
    HEADLESS_PROMPT_EVENT, HEADLESS_COMPACTION_EVENT, HEADLESS_COMPACTION_SKIPPED,
    INTERACTIVE_COMPACTION_EVENT, INTERACTIVE_COMPACTION_SKIPPED,
    "approval.requested", "approval.decided", "question.requested", "question.form.requested",
    "question.background.requested", "plan.proposed", "turn.closed",
})


class CancellationQueued(JournalConflict):
    """A durable stop request fenced off another admission."""


def _installed(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_turn_cancels'").fetchone()


def _request(db, workspace, turn):
    if _installed(db):
        return db.execute(
            "SELECT command_id,at FROM coding_turn_cancels WHERE workspace=? AND turn_id=?",
            (workspace, turn),
        ).fetchone()
    return None


def _boundaries(db, turn):
    return {row["kind"]: row["seq"] for row in db.execute(_BOUNDARIES, (turn,))}


def _receipt(turn, request, boundaries):
    stopped = boundaries.get("turn.cancelled")
    if stopped is not None:
        state = "archived" if "turn.archived" in boundaries else "stopped"
    elif boundaries:
        state = "superseded"
    else:
        state = "queued"
    return {"turn_id": turn, "command_id": request["command_id"], "at": request["at"],
            "state": state, "stop_seq": stopped}


def cancel_target(db, workspace, turn):
    if turn is None or _boundaries(db, turn):
        return {"turn_id": None, "at": None, "state": "idle"}
    tail = db.execute("SELECT tail FROM streams WHERE id=?", (turn,)).fetchone()[0]
    request = _request(db, workspace, turn)
    return {"turn_id": turn, "at": tail, "state": "queued" if request else "ready"}


def _headless_scope(db, workspace, turn):
    return db.execute("""
        SELECT s.tail FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND s.category='coding' AND e.kind='turn.opened'
        AND s.parent='' AND json_type(e.body,'$.headless_cancellation')='true'
    """, (workspace, turn)).fetchone()


def headless_cancel_target(db, workspace, turn):
    return cancel_target(db, workspace, turn if _headless_scope(db, workspace, turn) is not None else None)


def queue_cancel(journal, workspace, turn, command_id, at, *, pause_queue=False, headless=False):
    from wairu.sessions.followups import pause_followups

    with journal.transaction(write=True) as db:
        if headless:
            row = _headless_scope(db, workspace, turn)
            if row is None or at is None or pause_queue:
                raise ValueError("Choose a cancellable recorded headless turn and its current journal cursor")
            parent, tail = None, row["tail"]
        else:
            parent = conversation_parent(db, workspace, turn)
            if parent is None:
                raise ValueError("Unknown recorded interactive turn")
            tail = db.execute("SELECT tail FROM streams WHERE id=?", (turn,)).fetchone()[0]
        boundaries = _boundaries(db, turn)
        if existing := _request(db, workspace, turn):
            if at is not None and (existing["command_id"], existing["at"]) != (command_id, at):
                raise JournalConflict("A different cancellation is already recorded for this turn")
            receipt = _receipt(turn, existing, boundaries)
            if pause_queue and receipt["state"] in ("queued", "stopped"):
                pause_followups(db, workspace, parent)
            return receipt
        # A coordinator handling its own transport's cancellation uses its live
        # turn under this transaction. Companion callers still supply a cursor.
        if at is None:
            at = tail
        if boundaries or tail != at:
            raise JournalConflict("Turn changed. Refresh before cancelling")
        db.execute("""
            CREATE TABLE IF NOT EXISTS coding_turn_cancels (
                workspace TEXT NOT NULL, turn_id TEXT NOT NULL, command_id TEXT NOT NULL, at INTEGER NOT NULL,
                PRIMARY KEY (workspace,turn_id)
            ) WITHOUT ROWID
        """)
        db.execute(
            "INSERT INTO coding_turn_cancels VALUES (?,?,?,?)", (workspace, turn, command_id, at),
        )
        if pause_queue:
            pause_followups(db, workspace, parent)
        return _receipt(turn, {"command_id": command_id, "at": at}, {})


def describe_cancellation(receipt):
    if receipt.get("headless") and receipt["state"] == "stopped":
        return "Headless turn cancelled"
    return {
        "queued": "Cancellation queued",
        "stopped": "Turn stopped · archive pending",
        "archived": "Turn cancelled and archived",
        "superseded": "Turn settled or archived before cancellation",
    }[receipt["state"]]


def cancel_status(db, workspace, turn, command_id):
    if (request := _request(db, workspace, turn)) and request["command_id"] == command_id:
        return _receipt(turn, request, _boundaries(db, turn))
    return None


def require_no_cancel(db, workspace, turn, kind):
    if kind in PROTECTED_ADMISSIONS and _request(db, workspace, turn):
        raise CancellationQueued("Cancellation is queued for this turn")


def cancellation_requested_in(db, workspace, turn):
    return _request(db, workspace, turn) is not None


def confirm_cancel(db, workspace, turn, request):
    saved = _request(db, workspace, turn)
    if saved is None or dict(saved) != request:
        raise JournalConflict("The queued cancellation changed")


def cancellation_receipt(db, workspace, turn):
    if request := _request(db, workspace, turn):
        return _receipt(turn, request, _boundaries(db, turn))
    return None


def pending_cancellation(receipts):
    try:
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            terminal = {"turn.closed", "turn.archived"}
            if receipts.opened.get("headless_cancellation"):
                terminal.add("turn.cancelled")
            if (request := _request(db, receipts.workspace, receipts.id)) and not (
                terminal & _boundaries(db, receipts.id).keys()
            ):
                return dict(request)
    except (FileNotFoundError, UninitializedJournal):
        # Headless direct routes can still be preparing the opening receipt.
        pass
    return None


async def record_cancellation(receipts, request):
    """Reload after unwinding the active worker, while holding the turn lease."""
    await asyncio.to_thread(receipts.load)
    if receipts.closed or receipts.archived:
        return
    await _stop_recorded_foreground_jobs(receipts, request)
    if not receipts.cancelled:
        def bind(db):
            confirm_cancel(db, receipts.workspace, receipts.id, request)
            if receipts.opened.get("headless_cancellation"):
                from wairu.sessions.swarm_scheduling import retire_cancelled_turn_slots

                retire_cancelled_turn_slots(db, receipts.workspace, receipts.id)

        await receipts.add("turn.cancelled", "", before_insert=bind, **request)


async def _stop_recorded_foreground_jobs(receipts, request):
    job_ids = [
        job_id for key, effect in receipts.effects.items()
        if key not in receipts.results and (job_id := (effect.get("proof") or {}).get("foreground_job"))
    ]
    if not job_ids:
        return

    from wairu.sessions.foreground_jobs import stop_foreground_job
    from wairu.sessions.process_jobs import ProcessJobs

    # The effect receipt can precede job admission. A replacement owner may
    # find the admitted supervisor still running after the original host died.
    def check_request():
        with receipts.journal.transaction() as db:
            confirm_cancel(db, receipts.workspace, receipts.id, request)

    await asyncio.to_thread(check_request)
    owner = receipts.opened.get("parent_session") or f"headless-{receipts.id}"
    jobs = ProcessJobs(receipts.journal, receipts.workspace, owner)
    for job_id in job_ids:
        await stop_foreground_job(jobs, job_id, receipts.id)


async def cancel_headless_turn(journal, workspace, turn_id, command_id, at):
    from wairu.sessions.coding_receipts import CodingReceipts

    receipt = await asyncio.to_thread(queue_cancel, journal, workspace, turn_id, command_id, at, headless=True)
    if receipt["state"] == "queued":
        turn = CodingReceipts(journal, workspace, turn_id)
        try:
            with turn.claim():
                await record_cancellation(turn, {key: receipt[key] for key in ("command_id", "at")})
        except CoordinatorBusy:
            pass  # The active coordinator observes the same durable request.
        with journal.transaction() as db:
            db.execute("BEGIN")
            receipt = cancellation_receipt(db, workspace, turn_id)
    return receipt


async def run_cancellable(receipts, work):
    """Complete the normal worker or drain it before handing off to archive."""
    if request := await asyncio.to_thread(pending_cancellation, receipts):
        return request, ""
    task = asyncio.create_task(work())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.15)
            # A guarded admission can see the request before the polling loop.
            # Only the durable request authorizes cancellation and recovery.
            try:
                request = await asyncio.to_thread(pending_cancellation, receipts)
            except sqlite3.OperationalError as exc:
                # After a timed-out wait the worker is still live: real SQLite
                # contention on this optional probe must neither authorize
                # cancellation nor count as its absence. The next poll
                # iteration simply re-reads, and unrelated errors propagate.
                if task.done() or not _is_contention(exc):
                    raise
                continue
            if request:
                return request, ""
            if done:
                if task.cancelled() and receipts.opened:
                    # The worker may have been interrupted after committing a receipt.
                    await asyncio.to_thread(receipts.load)
                    if request := await asyncio.to_thread(pending_cancellation, receipts):
                        return request, ""
                    step = receipts.inflight
                    if step is not None and not (receipts.closed or receipts.cancelled or receipts.archived):
                        from wairu.sessions.coding_receipts import UnsettledTurn

                        if receipts.check_summary_inputs or (receipts.check_finish and step >= receipts.check_finish["step"]):
                            verdict = ("The required check was superseded." if receipts.check_summary_inputs
                                       else "The required check passed.")
                            detail = f"{verdict} The closing model request was interrupted before Wairu recorded a reply."
                        else:
                            detail = f"Model step {step + 1} was interrupted before Wairu recorded a reply."
                        raise UnsettledTurn("provider_outcome_unknown", detail)
                return None, task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
