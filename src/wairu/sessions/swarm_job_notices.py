"""Read committed reviewer completions through the owning conversation's job grants."""

from __future__ import annotations

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.process_jobs import COMPLETION_LIMIT, JobCursorError, JobError
from wairu.sessions.swarm_submissions import operator_parent

REVIEW_STATES = frozenset({"completed", "failed", "cancelled", "needs_recovery"})

# The owning job and the batch opening must agree before a member result is
# visible. The event row ID supplies commit order across batches in one journal.
_MEMBERS = """
    FROM local_job_store.local_jobs AS job
    JOIN streams AS batch ON batch.id=json_extract(job.swarm_review,'$.batch')
    JOIN events AS opening ON opening.stream=batch.id AND opening.seq=1 AND opening.kind='batch.opened'
    JOIN events AS receipt ON receipt.stream=batch.id AND receipt.kind='member.result'
    WHERE job.workspace=:workspace AND job.owner=:owner AND job.swarm_review IS NOT NULL
      AND batch.workspace=:workspace AND batch.category='swarm' AND batch.parent=:parent
      AND json_extract(opening.body,'$.operator_submission.version') IN (1,3)
      AND json_extract(opening.body,'$.operator_submission.sha256')=json_extract(job.swarm_review,'$.sha256')
      AND json_type(receipt.body,'$.generation')='integer'
      AND json_type(receipt.body,'$.ordinal')='integer'
      AND json_extract(receipt.body,'$.generation')>=1
      AND json_extract(receipt.body,'$.ordinal') BETWEEN 1 AND json_array_length(opening.body,'$.items')
      AND json_type(receipt.body,'$.result.ok') IN ('true','false')
"""


def review_completions(journal, jobs, after=None, limit=COMPLETION_LIMIT):
    if ((after is not None and (type(after) is not int or not 0 <= after <= 2**63 - 1))
            or type(limit) is not int or not 1 <= limit <= COMPLETION_LIMIT):
        raise JobError("Use a nonnegative completion cursor and a bounded page")
    rows, through = [], 0
    if jobs.journal.path.is_file():
        try:
            with journal.transaction() as db:
                db.execute("ATTACH DATABASE ? AS local_job_store", (jobs.journal.path.absolute().as_uri() + "?mode=ro",))
                db.execute("BEGIN")
                if any(row["name"] == "swarm_review" for row in db.execute("PRAGMA local_job_store.table_info(local_jobs)")):
                    scope = {"workspace": jobs.workspace, "owner": jobs.owner, "parent": operator_parent(jobs.workspace),
                             "after": after, "limit": limit}
                    through = db.execute("SELECT coalesce(max(receipt.rowid),0) " + _MEMBERS, scope).fetchone()[0]
                    if after is not None and after < through:
                        rows = db.execute("""
                            SELECT receipt.rowid AS sequence, min(job.id) AS job_id, batch.id AS batch_id,
                                json_extract(receipt.body,'$.generation') AS generation,
                                json_extract(receipt.body,'$.ordinal') AS member,
                                CASE
                                    WHEN json_extract(receipt.body,'$.result.cancelled')=1 THEN 'cancelled'
                                    WHEN json_extract(receipt.body,'$.result.recovery_state') IS NOT NULL THEN 'needs_recovery'
                                    WHEN json_extract(receipt.body,'$.result.ok')=1 THEN 'completed'
                                    ELSE 'failed'
                                END AS state
                            """ + _MEMBERS + """
                            AND receipt.rowid>:after GROUP BY receipt.rowid ORDER BY receipt.rowid LIMIT :limit
                        """, scope).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            pass
    if after is not None and after > through:
        raise JobCursorError(through)
    cursor = rows[-1]["sequence"] if rows else through
    return {"records": [dict(row) for row in rows], "next_after": cursor, "through": through, "has_more": cursor < through}


def review_result_command(row):
    return f"/swarm result {row['batch_id']} {row['member']} --generation {row['generation']}"
