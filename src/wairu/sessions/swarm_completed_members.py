"""Keep final worker deliveries until the coordinator publishes them."""

import json

from wairu.sessions.journal import JournalConflict, contract_bytes, contract_digest
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_control import member_stops_in
from wairu.sessions.swarm_evidence import MISSING_FOREGROUND_READS, verify_member_read_result
from wairu.sessions.swarm_submissions import admitted_draft_check
from wairu.sessions.swarm_worktrees import (
    member_worktrees,
    validate_required_edit_result,
    worker_settlement,
)
from wairu.sessions.tool_outcomes import TOOL_REJECTED

_TABLE = "swarm_completed_members"


class RetainedSwarmResults(JournalConflict):
    """A generation has results that can still be published."""


def is_foreground_swarm_effect(effect):
    return (isinstance(effect, dict) and isinstance(effect.get("turn"), str)
            and not {"goal", "workflow", "root_batch"}.intersection(effect))


def keeps_member_completions(manifest):
    operator = manifest.get("operator_submission")
    parent = manifest.get("parent_effect")
    if not parent:
        return bool(operator)
    if operator or not isinstance(parent, dict):
        return False
    return (
        is_foreground_swarm_effect(parent)
        or (isinstance(parent.get("workflow"), str) and isinstance(parent.get("review"), dict))
        or (isinstance(parent.get("root_batch"), str) and isinstance(parent.get("turn"), str))
        or isinstance(parent.get("goal"), str)
    )


def _has_completions(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (_TABLE,)).fetchone() is not None


def retain_completed_member_in(db, receipt, body):
    """Write the original coordinator payload at the finished worker's start coordinate."""
    generation, ordinal = body["generation"], body["ordinal"]
    row = db.execute(
        """SELECT e.seq, e.body, o.body AS opening,
                  (SELECT kind FROM events WHERE stream=s.id AND seq=s.tail) AS last_kind,
                  (SELECT body FROM events WHERE stream=s.id AND kind IN ('batch.resumed','batch.opened')
                   ORDER BY seq DESC LIMIT 1) AS admission,
                  (SELECT body FROM events WHERE stream=s.id AND command=?) AS publication
           FROM streams s
           JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='batch.opened'
           JOIN events e ON e.stream=s.id AND e.command=? AND e.kind='member.started'
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
        (f"{generation}:result-{ordinal}", f"{generation}:start-{ordinal}", receipt.id, receipt.workspace, receipt.parent),
    ).fetchone()
    if row is None:
        raise JournalConflict("The completed worker has no matching start receipt")
    if row["publication"] is not None:
        if json.loads(row["publication"]) != body:
            raise JournalConflict("The worker already published a different result")
        return
    manifest, start = json.loads(row["opening"]), json.loads(row["body"])
    if (not keeps_member_completions(manifest)
            or row["last_kind"] == "batch.closed" or json.loads(row["admission"])["generation"] != generation
            or start["ordinal"] != ordinal or start["generation"] != generation
            or type(start.get("stream_origin")) is not int):
        raise JournalConflict("The completed worker is outside the active Swarm generation")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_completed_members (
        batch TEXT NOT NULL REFERENCES streams(id), generation INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        start_seq INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY(batch, generation, ordinal))""")
    pin = {"batch": receipt.id, "start_seq": row["seq"], "body": body}
    digest = contract_digest(pin)
    db.execute(
        """INSERT INTO swarm_completed_members VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(batch, generation, ordinal) DO NOTHING""",
        (receipt.id, generation, ordinal, row["seq"], contract_bytes(body).decode(), digest),
    )
    saved = db.execute(
        "SELECT digest FROM swarm_completed_members WHERE batch=? AND generation=? AND ordinal=?",
        (receipt.id, generation, ordinal),
    ).fetchone()
    if saved["digest"] != digest:
        raise JournalConflict("The worker already retained a different completion")


def retained_member_positions_in(db, batch, generation, cursor):
    if not _has_completions(db):
        return set()
    return {row["ordinal"] for row in db.execute(
        """SELECT ordinal FROM swarm_completed_members
           WHERE batch=? AND generation=? AND start_seq<=?""", (batch, generation, cursor),
    )}


def retained_member_body_in(db, receipt, starts, ordinal):
    row = db.execute(
        """SELECT start_seq, payload, digest FROM swarm_completed_members
           WHERE batch=? AND generation=? AND ordinal=?""", (receipt.id, receipt.generation, ordinal),
    ).fetchone()
    start = starts.get((ordinal, receipt.generation))
    if row is None or not start or row["start_seq"] != start["sequence"] or "origin" not in start:
        raise JournalConflict("The retained worker completion changed")
    body = json.loads(row["payload"])
    pin = {"batch": receipt.id, "start_seq": row["start_seq"], "body": body}
    if (not isinstance(body, dict) or body.keys() != {"ordinal", "generation", "result"}
            or body["ordinal"] != ordinal or body["generation"] != receipt.generation
            or not isinstance(result := body["result"], dict) or result.get("ok") is not True
            or any(result.get(key) for key in ("cancelled", "timed_out", "recovery_state"))
            or row["digest"] != contract_digest(pin)):
        raise JournalConflict("The retained worker completion failed verification")
    return body, row["start_seq"]


def discard_member_completions_in(db, batch, generation, ordinal=None):
    if _has_completions(db):
        if ordinal is None:
            db.execute("DELETE FROM swarm_completed_members WHERE batch=? AND generation=?", (batch, generation))
        else:
            db.execute(
                "DELETE FROM swarm_completed_members WHERE batch=? AND generation=? AND ordinal=?",
                (batch, generation, ordinal),
            )


def _unpublished_completions_in(db, receipt, generation):
    positions = retained_member_positions_in(db, receipt.id, generation, receipt.tail)
    if not positions:
        return set()
    stops = member_stops_in(db, receipt.workspace, receipt.id)
    return {ordinal for ordinal in positions if (generation, ordinal) not in stops}


def require_published_completions_in(db, receipt):
    previous = receipt.generation - 1
    if _unpublished_completions_in(db, receipt, previous):
        raise ValueError("Use swarm recovery to settle the retained worker results before starting a new generation")
    discard_member_completions_in(db, receipt.id, previous)


def close_member_completions_in(db, receipt, state):
    if state != "cancelled" and _unpublished_completions_in(db, receipt, receipt.generation):
        raise RetainedSwarmResults("Use swarm recovery to settle the retained worker results")
    discard_member_completions_in(db, receipt.id, receipt.generation)


def validate_member_result_in(db, receipt, manifest, body):
    """Apply the same evidence checks on live publication and offline recovery."""
    verify_member_read_result(db, receipt, body)
    result = body["result"]
    checked = manifest.get("foreground_required_reads") or (
        (manifest.get("parent_effect") or {}).get("root_batch") and manifest.get("member_required_reads")
    )
    if (checked and not (result.get("read_evidence") or {}).get("verified")
            and (result.get("ok") or result.get("summary") != MISSING_FOREGROUND_READS)):
        raise ValueError("A result without its required reads cannot publish a worker report")
    ordinal = body["ordinal"]
    bindings = member_worktrees(manifest)
    binding = bindings[ordinal - 1] if bindings else None
    restart = db.execute("""SELECT json_extract(resume.body,'$.worktree_restart.checkpoint') AS checkpoint
        FROM events AS start JOIN events AS resume ON resume.stream=start.stream AND resume.kind='batch.resumed'
          AND json_extract(resume.body,'$.generation')=json_extract(start.body,'$.stream_origin')
          AND json_extract(resume.body,'$.worktree_restart.member')=?
        WHERE start.stream=? AND start.kind='member.started' AND start.command=?""",
        (ordinal, receipt.id, f"{receipt.generation}:start-{ordinal}")).fetchone() if binding else None
    validate_required_edit_result(manifest, ordinal, binding, result,
                                  restart_checkpoint=json.loads(restart["checkpoint"]) if restart else None)
    if "required_edits" in result:
        from wairu.sessions.swarm_required_paths import verify_worker_path_receipts

        verify_worker_path_receipts(db, receipt, ordinal, binding, result)
    if result.get("error") == TOOL_REJECTED and result.get("transcript"):
        from wairu.sessions.swarm_rejected_proposal import verify_rejected_member

        verify_rejected_member(db, receipt, body)
    if {"lite_verified_draft_cutoff", "darwin_verified_draft_stop"} & result.keys():
        from wairu.sessions.swarm_rejected_proposal import verify_checked_host_member

        verify_checked_host_member(db, receipt, body)
    checked = "verified_draft" in result or "incomplete_draft" in result
    if checked or result.get("failed_draft"):
        from wairu.sessions.swarm_draft_checks import (
            inherited_incomplete_draft_in,
            passing_draft_in,
            read_failed_draft_in,
        )

        if not (pin := admitted_draft_check(manifest, ordinal)):
            raise ValueError("A draft verdict requires an admitted writer check")
        if checked:
            incomplete = "incomplete_draft" in result
            checkpoint = worker_settlement(binding, result, allow_incomplete=incomplete)
            verdict = result["incomplete_draft"]["verification"] if incomplete else result["verified_draft"]
            start = db.execute("SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
                               (receipt.id, f"{receipt.generation}:start-{ordinal}")).fetchone()
            origin = json.loads(start["body"]).get("stream_origin") if start else None
            if incomplete and not result["worktree_writes"]:
                inherited = (continuation_records(manifest) or [])
                matches = (ordinal <= len(inherited)
                           and inherited_incomplete_draft_in(db, receipt.workspace, inherited[ordinal - 1])
                           == result["incomplete_draft"])
            else:
                matches = (type(origin) is int
                           and passing_draft_in(db, receipt, ordinal, origin, pin) == (checkpoint, verdict))
            if result.get("failed_draft") or not matches:
                raise ValueError("The writer's verification differs from its settled draft")
        elif seal := result.get("failed_draft"):
            worker_settlement(binding, result, draft_failure=seal)
            read_failed_draft_in(db, receipt.workspace, seal, pin, publisher=(receipt.id, ordinal))
