"""Read committed reviewer completions through the owning conversation's job grants."""

from __future__ import annotations

import re
from contextlib import contextmanager

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.process_jobs import COMPLETION_LIMIT, JobCursorError, JobError
from wairu.sessions.swarm_submissions import operator_parent

REVIEW_STATES = frozenset({"completed", "failed", "cancelled", "needs_recovery"})
MODEL_NOTICE_LIMIT = 3
_HANDLE = re.compile(r"[0-9a-f]{32}")

# The owning job and the admitted batch must agree before either usage or
# completion receipts can be attributed to the conversation.
_REVIEW_JOIN = """
    FROM local_job_store.local_jobs AS job
    JOIN streams AS batch ON batch.id=json_extract(job.swarm_review,'$.batch')
    JOIN events AS opening ON opening.stream=batch.id AND opening.seq=1 AND opening.kind='batch.opened'
"""
_REVIEW_SCOPE = """
    WHERE job.workspace=:workspace AND job.owner=:owner AND job.swarm_review IS NOT NULL
      AND batch.workspace=:workspace AND batch.category='swarm' AND batch.parent=:parent
      AND (json_extract(opening.body,'$.operator_submission.version') IN (1,3)
           OR (:with_saved_transcript AND json_extract(opening.body,'$.operator_submission.version')=4))
      AND json_extract(opening.body,'$.operator_submission.sha256')=json_extract(job.swarm_review,'$.sha256')
"""
_MEMBERS = _REVIEW_JOIN + """
    JOIN events AS receipt ON receipt.stream=batch.id AND receipt.kind='member.result'
""" + _REVIEW_SCOPE + """
      AND json_type(receipt.body,'$.generation')='integer'
      AND json_type(receipt.body,'$.ordinal')='integer'
      AND json_extract(receipt.body,'$.generation')>=1
      AND json_extract(receipt.body,'$.ordinal') BETWEEN 1 AND json_array_length(opening.body,'$.items')
      AND json_type(receipt.body,'$.result.ok') IN ('true','false')
"""
_REVIEW_RESULT_COLUMNS = """
    receipt.rowid AS sequence, min(job.id) AS job_id, batch.id AS batch_id,
    json_extract(receipt.body,'$.generation') AS generation,
    json_extract(receipt.body,'$.ordinal') AS member,
    CASE
        WHEN json_extract(receipt.body,'$.result.cancelled')=1 THEN 'cancelled'
        WHEN json_extract(receipt.body,'$.result.recovery_state') IS NOT NULL THEN 'needs_recovery'
        WHEN json_extract(receipt.body,'$.result.ok')=1 THEN 'completed'
        ELSE 'failed'
    END AS state
"""


@contextmanager
def review_job_snapshot(journal, jobs):
    """Open a read snapshot, including typed job admissions when the store exists."""
    with journal.transaction() as db:
        db.execute("BEGIN")
        yield db, attach_review_job_store(db, jobs)


def attach_review_job_store(db, jobs):
    if not jobs.journal.path.is_file():
        return False
    db.execute("ATTACH DATABASE ? AS local_job_store", (jobs.journal.path.absolute().as_uri() + "?mode=ro",))
    return any(row["name"] == "swarm_review" for row in db.execute("PRAGMA local_job_store.table_info(local_jobs)"))


def _review_scope(jobs, *, with_saved_transcript=False):
    return {"workspace": jobs.workspace, "owner": jobs.owner, "parent": operator_parent(jobs.workspace),
            "with_saved_transcript": with_saved_transcript}


def owned_background_batches(db, jobs, *, job_id=None):
    return db.execute(
        "SELECT DISTINCT batch.id, opening.body " + _REVIEW_JOIN + _REVIEW_SCOPE
        + " AND (:job IS NULL OR job.id=:job)",
        {**_review_scope(jobs), "job": job_id},
    )


def review_completions(journal, jobs, after=None, limit=COMPLETION_LIMIT):
    if ((after is not None and (type(after) is not int or not 0 <= after <= 2**63 - 1))
            or type(limit) is not int or not 1 <= limit <= COMPLETION_LIMIT):
        raise JobError("Use a nonnegative completion cursor and a bounded page")
    rows, through = [], 0
    if jobs.journal.path.is_file():
        try:
            with review_job_snapshot(journal, jobs) as (db, has_reviews):
                if has_reviews:
                    scope = {**_review_scope(jobs), "after": after, "limit": limit}
                    through = db.execute("SELECT coalesce(max(receipt.rowid),0) " + _MEMBERS, scope).fetchone()[0]
                    if after is not None and after < through:
                        rows = db.execute("SELECT " + _REVIEW_RESULT_COLUMNS + _MEMBERS + """
                            AND receipt.rowid>:after GROUP BY receipt.rowid ORDER BY receipt.rowid LIMIT :limit
                        """, scope).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            pass
    if after is not None and after > through:
        raise JobCursorError(through)
    cursor = rows[-1]["sequence"] if rows else through
    return {"records": [dict(row) for row in rows], "next_after": cursor, "through": through, "has_more": cursor < through}


def review_history(journal, jobs, before=None, limit=20, *, with_saved_transcript=False, worker_prefix=""):
    """Page through exact results, newest first, including completions before the client opened."""
    if jobs.owner is None:
        raise JobError("Choose a conversation to read its background reviews")
    if ((before is not None and (type(before) is not int or not 0 < before <= 2**63 - 1))
            or type(limit) is not int or not 1 <= limit <= COMPLETION_LIMIT):
        raise JobError("Use a positive review cursor and a bounded page")
    rows = []
    if jobs.journal.path.is_file():
        try:
            with review_job_snapshot(journal, jobs) as (db, has_reviews):
                if has_reviews:
                    rows = db.execute("SELECT " + _REVIEW_RESULT_COLUMNS + """,
                        receipt.seq AS receipt, receipt.at AS completed_at,
                        substr(json_extract(opening.body, '$.items[' ||
                            (json_extract(receipt.body,'$.ordinal') - 1) || ']'), 1, 120) AS assignment
                        """ + _MEMBERS + """
                        AND (:before IS NULL OR receipt.rowid < :before)
                        AND (NOT :with_saved_transcript OR (
                            json_type(receipt.body,'$.result.transcript')='object'
                            AND coalesce(json_extract(receipt.body,'$.result.cancelled'),0)=0
                        ))
                        AND (:worker_prefix='' OR instr(coalesce(
                            json_extract(opening.body, '$.continuations[' ||
                                (json_extract(receipt.body,'$.ordinal') - 1) || '].agent_id'),
                            batch.id || '/' || json_extract(receipt.body,'$.ordinal')
                        ), :worker_prefix)=1)
                        GROUP BY receipt.rowid ORDER BY receipt.rowid DESC LIMIT :limit
                    """, {**_review_scope(jobs, with_saved_transcript=with_saved_transcript),
                          "before": before, "limit": limit + 1, "worker_prefix": worker_prefix}).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            pass
    next_before = rows[limit - 1]["sequence"] if len(rows) > limit else None
    return {"records": [dict(row) for row in rows[:limit]], "next_before": next_before}


def workspace_writer_history(journal, workspace, before, limit, *, worker_prefix=""):
    """Read operator writer results available from the workspace roster."""
    try:
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT receipt.rowid AS sequence, batch.id AS batch_id, receipt.seq AS receipt,
                       json_extract(receipt.body,'$.ordinal') AS member
                FROM streams AS batch
                JOIN events AS opening ON opening.stream=batch.id AND opening.seq=1 AND opening.kind='batch.opened'
                JOIN events AS receipt ON receipt.stream=batch.id AND receipt.kind='member.result'
                WHERE batch.workspace=:workspace AND batch.category='swarm' AND batch.parent=:parent
                  AND json_extract(opening.body,'$.operator_submission.version')=4
                  AND json_type(receipt.body,'$.ordinal')='integer'
                  AND json_extract(receipt.body,'$.ordinal') BETWEEN 1 AND json_array_length(opening.body,'$.items')
                  AND json_type(opening.body, '$.member_worktrees[' ||
                      (json_extract(receipt.body,'$.ordinal') - 1) || ']')='object'
                  AND json_type(receipt.body,'$.result.transcript')='object'
                  AND coalesce(json_extract(receipt.body,'$.result.cancelled'),0)=0
                  AND (:before IS NULL OR receipt.rowid < :before)
                  AND (:worker_prefix='' OR instr(coalesce(
                      json_extract(opening.body, '$.continuations[' ||
                          (json_extract(receipt.body,'$.ordinal') - 1) || '].agent_id'),
                      batch.id || '/' || json_extract(receipt.body,'$.ordinal')
                  ), :worker_prefix)=1)
                ORDER BY receipt.rowid DESC LIMIT :limit
            """, {"workspace": workspace, "parent": operator_parent(workspace),
                  "before": before, "limit": limit + 1, "worker_prefix": worker_prefix}).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        rows = []
    return {"records": [dict(row) for row in rows[:limit]],
            "next_before": rows[limit - 1]["sequence"] if len(rows) > limit else None}


def review_result_command(row):
    command = f"/swarm result {row['batch_id']} {row['member']} --generation {row['generation']}"
    return f"{command} --receipt {row['receipt']}" if "receipt" in row else command


def review_history_label(row):
    label = f"{row['state'].replace('_', ' ')} · {row['batch_id'][:8]} · worker {row['member']} · gen {row['generation']}"
    assignment = " ".join((row.get("assignment") or "").split())
    assignment = "".join(char for char in assignment if char.isprintable())
    return f"{label} · {assignment}" if assignment else label


def parse_review_history_args(args):
    if args == ["reviews"]:
        return None
    if (len(args) == 3 and args[:2] == ["reviews", "--before"] and args[2].isascii() and args[2].isdecimal()
            and len(args[2]) <= 19 and 0 < int(args[2]) <= 2**63 - 1):
        return int(args[2])
    raise ValueError("Use /tasks or /tasks reviews [--before CURSOR].")


def format_review_history(page):
    lines = [f"{review_history_label(row)}\n  {review_result_command(row)}" for row in page["records"]]
    if page["next_before"] is not None:
        lines.append(f"Older results · /tasks reviews --before {page['next_before']}")
    return "\n".join(lines) or "No saved background reviews on this page."


def valid_review_completion(row):
    return (
        isinstance(row, dict) and row.keys() == {"sequence", "job_id", "batch_id", "generation", "member", "state"}
        and type(row["sequence"]) is int and 0 < row["sequence"] < 2**63
        and all(isinstance(row[key], str) and _HANDLE.fullmatch(row[key]) for key in ("job_id", "batch_id"))
        and isinstance(row["state"], str) and row["state"] in REVIEW_STATES
        and type(row["member"]) is int and 1 <= row["member"] <= 128
        and type(row["generation"]) is int and row["generation"] >= 1
    )


def valid_notice_selection(packet):
    if (not isinstance(packet, dict) or packet.keys() != {"after", "records"}
            or type(packet["after"]) is not int or not 0 <= packet["after"] < 2**63
            or not isinstance(packet["records"], list) or len(packet["records"]) > MODEL_NOTICE_LIMIT):
        return False
    position = packet["after"]
    for row in packet["records"]:
        if not valid_review_completion(row) or row["sequence"] <= position:
            return False
        position = row["sequence"]
    return True


def notice_tip(packet):
    return packet["records"][-1]["sequence"] if packet["records"] else packet["after"]


def conversation_notice_cursor(journal, workspace, owner):
    with journal.transaction() as db:
        row = db.execute("""
            SELECT json_extract(receipt.body,'$.review_notice_cursor') AS cursor
            FROM streams AS turn JOIN events AS receipt ON receipt.stream=turn.id
            WHERE turn.workspace=? AND turn.parent=? AND turn.category='coding'
              AND receipt.kind IN ('attempt.settled','attempt.reconciled')
              AND json_type(receipt.body,'$.review_notice_cursor')='integer'
            ORDER BY receipt.rowid DESC LIMIT 1
        """, (workspace, owner)).fetchone()
    return row["cursor"] if row is not None else None


def select_review_notices(turn, jobs):
    after = turn.review_notice_cursor
    if after is None:
        after = conversation_notice_cursor(turn.journal, turn.workspace, jobs.owner)
    if after is None:
        return {"after": jobs.review_completions()["through"], "records": []}
    try:
        page = jobs.review_completions(after, limit=MODEL_NOTICE_LIMIT)
    except JobCursorError as exc:
        return {"after": exc.through, "records": []}
    return {"after": after, "records": page["records"]}


def review_notice_guidance(rows, *, result_reader=False):
    instruction = (
        "Use read_swarm_result with the job ID, member and worker generation to read a completed finding."
        if result_reader else
        "Use wait_swarm with the job ID, member and generation to read a finding when needed."
    )
    return (
        f"Wairu observed these background reviewer completions. {instruction}\n" + "\n".join(
            f"Job {row['job_id']}, member {row['member']}, generation {row['generation']}: {row['state']}"
            for row in rows
        )
    )
