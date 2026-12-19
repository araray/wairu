"""Find archived evidence proposed by the parent in a settled native tool result."""

import json
import re

from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING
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


def parse_archive_proposal_reference(value):
    """Resolve a turn-local receipt or an unambiguous legacy event number."""
    match = re.fullmatch(r"(?:([a-f0-9]{32})#)?([1-9][0-9]{0,18})", str(value))
    if match is None or int(match[2]) >= 2**63:
        raise ValueError("Use TURN#RECEIPT for an archived Council read proposal.")
    return match[1], int(match[2])


def saved_archive_proposal(journal, workspace, parent, reference=None):
    """Read the latest eligible proposal or an exact turn and receipt."""
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_job_results import read_job_swarm_result

    stream, sequence = parse_archive_proposal_reference(reference) if reference is not None else (None, None)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = db.execute(
                """SELECT e.stream, e.seq, e.body, s.category FROM streams s JOIN events e ON e.stream=s.id
                   WHERE s.workspace=:workspace AND s.parent=:parent
                     AND (:sequence IS NULL OR e.seq=:sequence) AND (:stream IS NULL OR e.stream=:stream)
                     AND ((s.category='coding' AND e.kind='tool.result'
                           AND json_extract(e.body,'$.result.tool_name')=:reader
                           AND json_type(e.body,'$.result.result.council_archive_proposal')='object')
                          OR (s.category=:darwin AND e.kind='darwin.checkpoint'
                           AND json_extract(e.body,'$.pending_read_observation.act.action.name')=:reader
                           AND json_type(CASE WHEN json_valid(json_extract(e.body,'$.pending_read_observation.result.content'))
                               THEN json_extract(e.body,'$.pending_read_observation.result.content') END,
                               '$.council_archive_proposal')='object'))
                     AND EXISTS (SELECT 1 FROM events close WHERE close.stream=s.id
                          AND close.kind=CASE s.category WHEN 'coding' THEN 'turn.closed' ELSE 'darwin.completed' END)
                   ORDER BY e.rowid DESC LIMIT 2""",
                {"workspace": workspace, "parent": parent, "sequence": sequence, "stream": stream,
                 "reader": READ_SWARM_RESULT, "darwin": INTERACTIVE_DARWIN_RECORDING},
            ).fetchall()
            if sequence is not None and stream is None and len(rows) > 1:
                raise ValueError("More than one turn has this archived proposal receipt. Use TURN#RECEIPT.")
            row = rows[0] if rows else None
            if row is not None:
                loader = _darwin_proposal if row["category"] == INTERACTIVE_DARWIN_RECORDING else _lite_proposal
                args, report, accepts_batch = loader(db, journal, workspace, parent, row)
    except UninitializedJournal:
        row = None
    if row is None:
        raise ValueError("No settled archived Council proposal was found in this conversation.")
    proposal = report.get("council_archive_proposal") or {}
    selectors = _selectors(args.get("council_read_id"), args.get("council_seats"))
    batch = proposal.get("batch_id")
    job_id, batch_id = args.get("job_id"), args.get("batch_id")
    if (not isinstance(batch, str) or not re.fullmatch(r"[a-f0-9]{32}", batch)
            or job_id != report.get("job_id") or (job_id is None) == (batch_id is None)
            or (batch_id is not None and (not accepts_batch or batch_id != batch))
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
    return f"{row['stream']}#{row['seq']}", [f"{seat}={batch}/{selectors['read_id']}" for seat in selectors["seats"]]


def _lite_proposal(db, journal, workspace, parent, row):
    from wairu.sessions.coding_receipts import CodingReceipts

    turn = CodingReceipts(journal, workspace, row["stream"], parent=parent)
    turn.load_in(db)
    profile = turn.opened.get("swarm_result_sources")
    if (not turn.interactive or not turn.closed or turn.opened.get("parent_session") != parent
            or profile not in (COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES, FOREGROUND_SWARM_RESULT_SOURCES)):
        raise ValueError("The Council proposal does not belong to a settled native turn in this conversation.")
    key = next((key for key, seq in turn.result_sequences.items() if seq == row["seq"]), None)
    saved = turn.results.get(key, {})
    result = saved.get("result", {})
    call = next((call for call in turn.steps.get(saved.get("step"), {}).get("calls", ())
                 if call["id"] == result.get("call_id") and call["name"] == READ_SWARM_RESULT), None)
    if call is None or saved.get("executed") is not True or result.get("success") is not True:
        raise ValueError("The Council proposal has no successful native worker result read.")
    return call["arguments"], result["result"], profile == FOREGROUND_SWARM_RESULT_SOURCES


def _darwin_proposal(db, journal, workspace, parent, row):
    from wairu.sessions.darwin_read_observation import (
        READ_OBSERVATION,
        DarwinReadObservation,
        swarm_result_observation_limit,
    )
    from wairu.sessions.darwin_recording import load_darwin_turn_in

    turn = load_darwin_turn_in(db, journal, workspace, row["stream"], parent=parent)
    if turn is None or turn.completed is None:
        raise ValueError("The Council proposal does not belong to a settled Darwin turn in this conversation.")
    limit = swarm_result_observation_limit(turn.opening["darwin_config"])
    checkpoint = DarwinReadObservation(turn, 0, {}, None, swarm_result_bytes=limit).load(
        json.loads(row["body"])[READ_OBSERVATION], {READ_SWARM_RESULT},
    )
    if checkpoint.result.tool_call_id != checkpoint.action.id:
        raise ValueError("The Council proposal differs from the recorded Darwin tool call.")
    return checkpoint.action.arguments, json.loads(checkpoint.result.content), True
