"""Find archived evidence proposed by the parent in a settled native tool result."""

import re

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.process_jobs import (
    COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES,
    FOREGROUND_SWARM_RESULT_SOURCES,
    READ_SWARM_RESULT,
)


def _selectors(read_id, seats):
    if not isinstance(read_id, str) or not re.fullmatch(r"[a-f0-9]{64}", read_id):
        raise ValueError("Use the exact archived read ID from the worker result.")
    if (not isinstance(seats, list) or not seats
            or not all(isinstance(seat, str) and re.fullmatch(r"[\w.-]+", seat) for seat in seats)
            or len(set(seats)) != len(seats)):
        raise ValueError("Choose distinct Council seat names for the archived read.")
    return {"read_id": read_id, "seats": seats}


def propose_archived_read(journal, workspace, ref, read_id, seats):
    from wairu.sessions.swarm_reads import _PAIR_BOUNDARY, inspect_read_evidence

    selectors = _selectors(read_id, seats)
    evidence = inspect_read_evidence(journal, workspace, ref.batch, read_id, member=ref.ordinal)
    receipt = evidence["receipt"]
    confirmation = receipt.get("confirmation") or {}
    if (evidence["status"] != "verified" or not evidence["lines"] or evidence.get("results_audience") == "owner"
            or confirmation.get("boundary") != _PAIR_BOUNDARY
            or confirmation.get("confirmed_generation", receipt["generation"]) != ref.generation):
        raise ValueError("Choose an archived read confirmed in this shareable result generation.")
    return {**selectors, **ref.coordinates(), "review": "/council tool proposal PRESET --budget ID"}


def saved_archive_proposal(journal, workspace, parent, sequence=None):
    """Read the most recent eligible proposal or one pinned to an event sequence."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_job_results import read_job_swarm_result

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT e.stream, e.seq FROM streams s JOIN events e ON e.stream=s.id
                   WHERE s.workspace=? AND s.category='coding' AND s.parent=?
                     AND e.kind='tool.result' AND (? IS NULL OR e.seq=?)
                     AND json_extract(e.body,'$.result.tool_name')=?
                     AND json_type(e.body,'$.result.result.council_archive_proposal')='object'
                     AND EXISTS (SELECT 1 FROM events close WHERE close.stream=s.id AND close.kind='turn.closed')
                   ORDER BY e.seq DESC LIMIT 1""",
                (workspace, parent, sequence, sequence, READ_SWARM_RESULT),
            ).fetchone()
            if row is not None:
                turn = CodingReceipts(journal, workspace, row["stream"], parent=parent)
                turn.load_in(db)
    except UninitializedJournal:
        row = None
    if row is None:
        raise ValueError("No settled archived Council proposal was found in this conversation.")
    profile = turn.opened.get("swarm_result_sources")
    if (not turn.interactive or not turn.closed or turn.opened.get("parent_session") != parent
            or profile not in (COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES, FOREGROUND_SWARM_RESULT_SOURCES)):
        raise ValueError("The Council proposal does not belong to a settled native turn in this conversation.")
    key = next((key for key, seq in turn.result_sequences.items() if seq == row["seq"]), None)
    saved = turn.results.get(key, {})
    result = saved.get("result", {})
    report = result.get("result") or {}
    proposal = report.get("council_archive_proposal") or {}
    call = next((call for call in turn.steps.get(saved.get("step"), {}).get("calls", ())
                 if call["id"] == result.get("call_id") and call["name"] == READ_SWARM_RESULT), None)
    if not call or saved.get("executed") is not True or result.get("success") is not True:
        raise ValueError("The Council proposal has no successful native worker result read.")
    args = call["arguments"]
    selectors = _selectors(args.get("council_read_id"), args.get("council_seats"))
    batch = proposal.get("batch_id")
    job_id, batch_id = args.get("job_id"), args.get("batch_id")
    if (not isinstance(batch, str) or not re.fullmatch(r"[a-f0-9]{32}", batch)
            or job_id != report.get("job_id") or (job_id is None) == (batch_id is None)
            or (batch_id is not None and (profile != FOREGROUND_SWARM_RESULT_SOURCES or batch_id != batch))
            or any(proposal.get(field) != value for field, value in selectors.items())
            or any(proposal.get(field) != report.get(field) for field in ("batch_id", "member", "generation", "receipt"))
            or any(proposal.get(field) != args.get(field) for field in ("member", "generation"))
            or (args.get("receipt") is not None and proposal.get("receipt") != args["receipt"])):
        raise ValueError("The Council proposal differs from the worker result requested by the parent.")
    current = read_job_swarm_result(
        journal, ProcessJobs(journal, workspace, parent), job_id, args["member"], args["generation"],
        batch_id=batch_id, receipt=report["receipt"], council_read_id=selectors["read_id"], council_seats=selectors["seats"],
    )
    if current["council_archive_proposal"] != proposal:
        raise ValueError("The saved Council proposal no longer matches the archived worker result.")
    return row["seq"], [f"{seat}={batch}/{selectors['read_id']}" for seat in selectors["seats"]]
