"""Journal admission and recovery state for managed worktree retirement."""

import json

REQUESTED = "worktree.retire_requested"
RETIRED = "worktree.retired"
CANCELLED = "worktree.retire_cancelled"
RETIREMENT_EVENTS = (REQUESTED, RETIRED, CANCELLED)

_LATEST = """SELECT kind FROM events WHERE stream={}
    AND kind IN ('worktree.retire_requested', 'worktree.retired', 'worktree.retire_cancelled')
    ORDER BY seq DESC LIMIT 1"""
_PENDING_REBASE = """SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
    WHERE s.workspace=(SELECT workspace FROM streams WHERE id={assignment})
      AND s.category='tower-rebase' AND s.parent={assignment}
      AND e.kind IN ('tower.rebase_admitted', 'tower.rebase_started', 'tower.rebase_staged') LIMIT 1"""


def retirement_state(events):
    current = None
    for event in events:
        kind, seq, body = event["kind"], event["seq"], event["body"]
        if kind == REQUESTED:
            if current and current["state"] != "cancelled":
                raise ValueError("Overlapping worktree retirement receipts")
            current = {**body, "state": "retire_pending", "request_seq": seq}
        elif kind in (RETIRED, CANCELLED):
            if not current or current["state"] != "retire_pending" or body["request_seq"] != current["request_seq"]:
                raise ValueError("Unmatched worktree retirement receipt")
            current.update(state="retired" if kind == RETIRED else "cancelled", settled_seq=seq)
    return current


def require_active_assignment(db, assignment):
    row = db.execute(_LATEST.format("?"), (assignment,)).fetchone()
    if row and row["kind"] != CANCELLED:
        raise ValueError("Worktree retirement is pending or complete")
    _require_no_rebase(db, assignment)


def _require_no_rebase(db, assignment):
    if db.execute(_PENDING_REBASE.format(assignment="?"), (assignment, assignment)).fetchone():
        raise ValueError("Finish or abort the pending Tower rebase for this assignment")


def worktree_owner(db, assignment):
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='swarm_worktree_owners'").fetchone():
        row = db.execute("SELECT batch, member FROM swarm_worktree_owners WHERE assignment=?", (assignment,)).fetchone()
        if row:
            return tuple(row)
    return None


def _require_settled_owner(db, batch, member, *, require_closed_batch):
    admissions = db.execute("""SELECT kind, body FROM events WHERE stream=?
        AND kind IN ('batch.opened', 'batch.resumed') ORDER BY seq DESC""", (batch,)).fetchall()
    if not admissions:
        raise ValueError("Missing swarm admission for the worktree owner")
    generation = json.loads(admissions[0]["body"])["generation"]
    if require_closed_batch and not db.execute(
        "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='batch.closed'",
        (batch, f"{generation}:close"),
    ).fetchone():
        raise ValueError("The worktree owner's swarm batch is still open")
    for admission in admissions:
        body = json.loads(admission["body"])
        if admission["kind"] == "batch.opened" or member in body["ordinals"]:
            row = db.execute("SELECT body FROM events WHERE stream=? AND command=? AND kind='member.result'",
                             (batch, f"{body['generation']}:result-{member}")).fetchone()
            if row:
                receipt = json.loads(row["body"])
                result = receipt["result"]
                if (receipt.get("generation"), receipt.get("ordinal")) == (body["generation"], member):
                    if not result.get("recovery_state") and (result.get("ok") is True or result.get("cancelled") is True):
                        return body["generation"]
            break
    raise ValueError("The worktree owner has no settled swarm result")


def require_idle(db, workspace, assignment, expected_owner, *, operation="retirement"):
    """Check work admitted before an operator changes the worktree."""
    if operation != "rebase":
        _require_no_rebase(db, assignment)
    if worktree_owner(db, assignment) != expected_owner:
        raise ValueError(f"Worktree ownership changed during {operation}")
    generation = (_require_settled_owner(db, *expected_owner, require_closed_batch=operation != "rebase")
                  if expected_owner else None)
    if landing := db.execute("""SELECT json_extract(opening.body, '$.scope') FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=s.tail
        JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=? AND s.category='tower-landing' AND s.parent=?
          AND e.kind IN ('tower.land_admitted', 'tower.land_checkout_started') LIMIT 1""",
        (workspace, assignment)).fetchone():
        label = "worktree" if landing[0] == "worktree" else "Tower"
        raise ValueError(f"Finish or abort the pending {label} integration before {operation}")
    if db.execute("""SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.workspace=? AND s.category='worktree-handoff-schedule'
          AND json_extract(e.body, '$.target.assignment')=? AND json_extract(e.body, '$.state')='active'
        LIMIT 1""", (workspace, assignment)).fetchone():
        raise ValueError(f"Pause the active worktree handoff schedule before {operation}")
    if db.execute("""SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.workspace=? AND s.category='worktree-handoff' AND s.parent=?
          AND e.kind<>'handoff.reviewed' AND NOT (e.kind='handoff.disposition' AND
            COALESCE(json_extract(e.body, '$.state'), '') IN (
              'reviewed', 'cancelled', 'candidate_stale', 'verification_failed', 'verification_unconfirmed'))
        LIMIT 1""", (workspace, assignment)).fetchone():
        raise ValueError(f"Finish or cancel the pending worktree handoff before {operation}")
    return generation


def install_rebase_fence(db):
    """Keep a resumed or continued writer from reclaiming a pending rebase checkout."""
    member = _PENDING_REBASE.format(assignment="json_extract(binding.value, '$.assignment')")
    handoff = _PENDING_REBASE.format(assignment="(SELECT parent FROM streams WHERE id=NEW.stream)")
    schedule = _PENDING_REBASE.format(assignment="json_extract(NEW.body, '$.target.assignment')")
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS fence_tower_rebase BEFORE INSERT ON events
        WHEN CASE
        WHEN NEW.kind IN ('batch.opened', 'batch.resumed') THEN EXISTS (
          SELECT 1 FROM json_each(CASE WHEN NEW.kind='batch.opened' THEN NEW.body
            ELSE (SELECT body FROM events WHERE stream=NEW.stream AND seq=1) END,
            '$.member_worktrees') AS binding
          WHERE (NEW.kind='batch.opened' OR CAST(binding.key AS INTEGER)+1 IN (
            SELECT value FROM json_each(NEW.body, '$.ordinals')))
            AND EXISTS ({member}))
        WHEN NEW.kind IN ('handoff.opened', 'handoff.retried') THEN EXISTS ({handoff})
        WHEN NEW.kind GLOB 'schedule.*' AND json_extract(NEW.body, '$.state')='active' THEN EXISTS ({schedule})
        END
        BEGIN SELECT RAISE(ABORT, 'Finish or abort the pending Tower rebase for this assignment'); END""")


def install_fence(db):
    """Fence new work, including from processes that predate retirement support."""
    db.execute("""CREATE INDEX IF NOT EXISTS worktree_retirement_tail ON events(stream, seq DESC)
        WHERE kind IN ('worktree.retire_requested', 'worktree.retired', 'worktree.retire_cancelled')""")
    member = _LATEST.format("json_extract(binding.value, '$.assignment')")
    handoff = _LATEST.format("s.parent")
    schedule = _LATEST.format("json_extract(NEW.body, '$.target.assignment')")
    assignment = _LATEST.format("NEW.stream")
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS fence_worktree_retirement BEFORE INSERT ON events
        WHEN CASE
        WHEN NEW.kind IN ('batch.opened', 'batch.resumed') THEN EXISTS (
          SELECT 1 FROM json_each(CASE WHEN NEW.kind='batch.opened' THEN NEW.body
            ELSE (SELECT body FROM events WHERE stream=NEW.stream AND seq=1) END,
            '$.member_worktrees') AS binding
          WHERE (NEW.kind='batch.opened' OR CAST(binding.key AS INTEGER)+1 IN (
            SELECT value FROM json_each(NEW.body, '$.ordinals')))
            AND ({member}) IN ('worktree.retire_requested', 'worktree.retired'))
        WHEN NEW.kind IN ('handoff.opened', 'handoff.retried') THEN EXISTS (
          SELECT 1 FROM streams s WHERE s.id=NEW.stream AND s.category='worktree-handoff'
            AND ({handoff}) IN ('worktree.retire_requested', 'worktree.retired'))
        WHEN NEW.kind GLOB 'schedule.*' AND json_extract(NEW.body, '$.state')='active' THEN EXISTS (
          SELECT 1 FROM streams s WHERE s.id=NEW.stream AND s.category='worktree-handoff-schedule'
            AND ({schedule}) IN ('worktree.retire_requested', 'worktree.retired'))
        WHEN NEW.kind NOT IN ('worktree.retired', 'worktree.retire_cancelled') THEN
          ({assignment}) IN ('worktree.retire_requested', 'worktree.retired')
        END
        BEGIN SELECT RAISE(ABORT, 'Worktree retirement is pending or complete'); END""")
