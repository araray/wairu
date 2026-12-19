"""Read worker reports and observe background reviews from their parent chat."""

from __future__ import annotations

import asyncio
import re
from contextlib import suppress

from wairu.plugins.swarm import MAX_MEMBERS
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, JournalWriter
from wairu.sessions.process_jobs import (
    ACTIVE_JOB_STATES,
    MAX_JOB_WAIT_SECONDS,
    JobError,
    valid_job_wait_seconds,
)
from wairu.sessions.swarm_brief import check_brief_read_bytes
from wairu.sessions.swarm_reads import bounded_swarm_read_quotes, page_swarm_read_quotes
from wairu.sessions.swarm_receipts import (
    operator_settlement_offer,
    read_swarm,
    settle_operator_swarm,
)
from wairu.sessions.swarm_submissions import operator_manifest
from wairu.sessions.swarm_view import (
    clip_swarm_text,
    select_worker_attempt,
    worker_result_page,
    worker_result_ref,
)

_PENDING = {"queued", "started", "stop_requested"}
_MAX_SELECTED = 4


def _admitted_roster(journal, workspace, binding):
    batch = binding["batch"]
    opening = operator_manifest(journal, workspace, batch)
    if opening is None:
        return None
    marker = opening["operator_submission"]
    if marker["version"] == 2 or marker["sha256"] != binding["sha256"]:
        raise JobError("The admitted batch differs from this background job")
    return read_swarm(journal, workspace, batch, include_result_sequences=True)


def read_job_swarm_result(journal, jobs, job_id, member, generation, *, page=1, receipt=None, read_bytes=0,
                          source_cursor=None, council_read_id=None, council_seats=None, batch_id=None):
    """Read a completed finding by its original worker generation."""
    if type(member) is not int or not 1 <= member <= MAX_MEMBERS:
        raise JobError("Select a positive swarm member number")
    if type(generation) is not int or not 0 < generation < 2**63:
        raise JobError("Select the worker generation reported in the completion or wait result")
    if (type(page) is not int or page < 1
            or (receipt is not None and (type(receipt) is not int or not 0 < receipt < 2**63))):
        raise JobError("Select a positive result page and receipt")
    check_brief_read_bytes(read_bytes, "read_bytes")
    if source_cursor is not None and not read_bytes:
        raise JobError("A source cursor requires a positive read_bytes allowance")

    batch, roster = owned_swarm_result_roster(journal, jobs, job_id, batch_id)
    ref, attempt = shareable_swarm_result(roster, batch, member, generation, receipt)
    # Internal errors and transcripts stay in the operator inspection surfaces.
    summary = attempt["result"].get("summary")
    view = worker_result_page(ref, {**attempt, "result": {"summary": summary}}, page)
    report = {**view.record(), "next_page": page + 1 if page < view.count else None,
              **({"job_id": job_id} if job_id is not None else {})}
    if council_read_id is not None or council_seats is not None:
        from wairu.sessions.council_archive_proposals import propose_archived_read

        report["council_archive_proposal"] = propose_archived_read(journal, jobs.workspace, ref, council_read_id, council_seats)
    if source_cursor is not None:
        report["historical_sources"] = page_swarm_read_quotes(
            journal, jobs.workspace, ref, source_cursor, read_bytes,
        )
    elif read_bytes:
        quotes, budget_limited, page_limited = bounded_swarm_read_quotes(
            journal, jobs.workspace, ref.batch, [(member, generation)], read_bytes,
        )
        report["historical_sources"] = {"quotes": quotes, "budget_limited": budget_limited, "page_limited": page_limited}
    return report


def owned_swarm_result_roster(journal, jobs, job_id, batch_id):
    if (job_id is None) == (batch_id is None):
        raise JobError("Choose exactly one job_id or batch_id for the worker result.")
    if batch_id is not None:
        return batch_id, _foreground_roster(journal, jobs.workspace, jobs.owner, batch_id)
    binding = jobs.swarm_review(job_id)
    roster = _admitted_roster(journal, jobs.workspace, binding)
    if roster is None:
        raise JobError("The background review has not been admitted")
    return binding["batch"], roster


def shareable_swarm_result(roster, batch, member, generation, receipt):
    worker, attempt = select_worker_attempt(roster, member, generation)
    if worker.get("results_audience") == "owner":
        raise JobError("This worker's finding is reserved for the owner. Inspect it with wairu swarm result.")
    ref = worker_result_ref(batch, member, attempt)
    if ref is None or attempt["state"] != "completed":
        raise JobError("This worker generation has no completed finding")
    if receipt is not None and receipt != ref.receipt:
        raise JobError("The worker result receipt does not match the requested receipt")
    return ref, attempt


def _foreground_roster(journal, workspace, conversation, batch):
    from wairu.sessions.swarm_parent import require_foreground_swarm
    from wairu.sessions.swarm_timeline import swarm_reader

    error = "Select a recorded foreground Swarm launched by this conversation."
    if not conversation or not isinstance(batch, str) or not re.fullmatch(r"[a-f0-9]{32}", batch):
        raise JobError(error)
    with journal.transaction() as db:
        db.execute("BEGIN")
        opening = next(journal.replay_in(db, workspace, "swarm", batch, through=1), None)
        if opening is None or opening["kind"] != "batch.opened":
            raise JobError(error)
        owner = swarm_reader(journal, db, workspace, batch)
        require_foreground_swarm(db, owner, opening["body"], conversation)
    return read_swarm(journal, workspace, batch, include_result_sequences=True)


def _selected_status(journal, jobs, job_id, binding, generation, members):
    job = jobs.inspect(job_id)
    batch = binding["batch"]
    workspace = jobs.workspace
    report = {"job_id": job_id, "job_state": job["state"], "batch_id": batch, "members": []}
    roster = _admitted_roster(journal, workspace, binding)
    if roster is None:
        return {**report, "batch_state": "awaiting_admission" if job["state"] in ACTIVE_JOB_STATES else "not_admitted"}

    if generation != roster["generation"]:
        return {**report, "batch_state": "generation_changed", "generation": roster["generation"]}
    if any(ordinal > len(roster["members"]) for ordinal in members):
        raise JobError("A selected member is outside the admitted swarm roster")
    for ordinal in members:
        member = roster["members"][ordinal - 1]
        private = member.get("results_audience") == "owner"
        result = {} if private else member.get("result") or {}
        report["members"].append({
            "ordinal": ordinal, "generation": member.get("generation", 1), "state": member["state"],
            "agent_id": member["agent_id"],
            **({"receipt": member["result_sequence"]} if "result_sequence" in member else {}),
            **({"results_audience": "owner"} if private else {}),
            **{key: clip_swarm_text(result[key], cap) for key, cap in (("summary", 1536), ("recovery_state", 128))
               if isinstance(result.get(key), str) and result[key]},
        })
    batch_state = roster["state"]
    if batch_state == "open" and job["state"] not in ACTIVE_JOB_STATES and not JournalWriter(
        journal, workspace, roster["session_id"], "swarm", batch,
    ).claimed():
        if offer := operator_settlement_offer(roster):
            report["settlement"] = offer
            batch_state = "ready_to_settle"
        else:
            batch_state = "coordinator_unavailable"
    return {**report, "batch_state": batch_state, "generation": generation}


async def wait_for_swarm(journal, jobs, job_id, members, wait_seconds, *, generation=1, mode="any",
                         steering_pending=None, settle_ready=False):
    """Wait for named member receipts and optionally settle an abandoned, fully recorded batch."""
    if (not isinstance(members, list) or not 1 <= len(members) <= _MAX_SELECTED
            or any(type(ordinal) is not int or not 1 <= ordinal <= MAX_MEMBERS for ordinal in members)
            or len(set(members)) != len(members)):
        raise JobError(f"Supply one to {_MAX_SELECTED} distinct swarm member numbers")
    if type(generation) is not int or generation < 1:
        raise JobError("Select a positive batch generation")
    if not valid_job_wait_seconds(wait_seconds):
        raise JobError(f"Wait must be between 0 and {MAX_JOB_WAIT_SECONDS} seconds")
    if mode not in ("any", "all"):
        raise JobError("Wait for any or all selected swarm members")
    if type(settle_ready) is not bool:
        raise JobError("settle_ready must be true or false")

    settled = all if mode == "all" else any
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    binding = await asyncio.to_thread(jobs.swarm_review, job_id)
    while True:
        report = await asyncio.to_thread(_selected_status, journal, jobs, job_id, binding, generation, members)
        if settle_ready and (offer := report.get("settlement")):
            if steering_pending is not None and await asyncio.to_thread(steering_pending):
                return {**report, "timed_out": False, "interrupted": "steering"}
            # A concurrent settlement or retry leaves a fresh scoped snapshot for the caller.
            with suppress(CoordinatorBusy, JournalConflict):
                await settle_operator_swarm(
                    journal, jobs.workspace, binding["batch"], offer["generation"], offer["through_seq"],
                )
            current = await asyncio.to_thread(_selected_status, journal, jobs, job_id, binding, generation, members)
            return {**current, "timed_out": False}
        if report["batch_state"] not in {"awaiting_admission", "open"} or (
            report["members"] and settled(row["state"] not in _PENDING for row in report["members"])
        ):
            return {**report, "timed_out": False}
        if (remaining := deadline - loop.time()) <= 0:
            return {**report, "timed_out": True}
        if steering_pending is not None and await asyncio.to_thread(steering_pending):
            return {**report, "timed_out": False, "interrupted": "steering"}
        await asyncio.sleep(min(0.2, remaining))
