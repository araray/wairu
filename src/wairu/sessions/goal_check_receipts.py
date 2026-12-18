"""Read goal verifier receipts and observe their per-check leases."""

from uuid import UUID, uuid5

from wairu.sessions.journal import JournalWriter, journal_elapsed_us
from wairu.sessions.tool_inventory_receipts import _event_body
from wairu.sessions.worktree_verifiers import counter_evidence, verifier_test_evidence

GOAL_CHECK_CATEGORY = "goal-candidate-checks"


def verification_id(batch, *, baseline):
    return uuid5(UUID(batch), "base-checks/v1" if baseline else "candidate-checks/v1").hex


def check_lease(writer, name):
    identifier = uuid5(UUID(writer.id), f"check-lease/v1/{name}").hex
    return JournalWriter(writer.journal, writer.workspace, writer.parent, writer.category, identifier)


def check_rows_in(db, writer, *, before_event=None):
    rows = db.execute("""
        SELECT events.seq, events.kind, events.at, events.digest, events.body
        FROM events JOIN streams ON streams.id=events.stream
        WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?
          AND (? IS NULL OR events.rowid<?) ORDER BY events.seq
        """, (writer.id, writer.workspace, writer.parent, writer.category, before_event, before_event))
    return [{"seq": row["seq"], "kind": row["kind"], "at": row["at"],
             "body": _event_body(row, label="goal candidate check")} for row in rows]


def goal_check_activity_in(db, journal, workspace, session, goal, *, scope=None, before_event=None):
    """Read check progress for the selected goal and its retained baseline."""
    if not (execution := goal.get("execution")):
        return {}
    round_ = execution["round"]
    scopes = (
        ("baseline", execution.get("baseline"), round_["state"] == "checking_base"),
        ("candidate", round_.get("verification"), round_["state"] == "pending" and execution.get("verify_rounds")),
    )
    activity = {}
    for phase, settled, pending in scopes:
        if scope is not None and phase != scope:
            continue
        if before_event is not None and round_["state"] == "expired" and phase == scope:
            pending = phase == "baseline" or execution.get("verify_rounds") is True
        if not settled and not pending:
            continue
        baseline = phase == "baseline"
        batch = settled.get("batch") if settled else round_["batch"]
        if batch is None:
            continue
        identifier = verification_id(batch, baseline=baseline)
        if settled and settled.get("id") != identifier:
            continue
        expected = {"version": 1, "batch": batch, "assignment": goal["assignment"],
                    "profile_sha256": goal["profile_sha256"]}
        if baseline:
            expected["baseline"] = True
        checkpoint = settled or (round_["baseline_input"]["checkpoint"] if baseline else {})
        expected.update({key: checkpoint[key] for key in ("base", "head", "content_sha256") if key in checkpoint})
        writer = JournalWriter(journal, workspace, session, GOAL_CHECK_CATEGORY, identifier)
        checks = _check_activity_in(db, writer, expected, settled, before_event=before_event)
        if checks:
            activity[phase] = {"id": identifier, "checks": checks}
    return activity


def _check_activity_in(db, writer, expected, settled, *, before_event=None):
    rows = check_rows_in(db, writer, before_event=before_event)
    if not rows or rows[0]["kind"] != "candidate.opened":
        return []
    proof = rows[0]["body"]
    if any(proof.get(key) != value for key, value in expected.items()):
        return []
    if "baseline" not in expected and "baseline" in proof:
        return []
    starts, checks = {}, {}
    for row in rows[1:]:
        body = row["body"]
        name = body["name"]
        if row["kind"] == "candidate.check.started":
            starts[name] = row["at"]
            checks[name] = {"name": name, "state": "unconfirmed", "seq": row["seq"], "started_at": row["at"]}
        elif row["kind"] == "candidate.check.finished" and name in starts:
            elapsed = journal_elapsed_us(starts[name], row["at"])
            checks[name] = {"name": name, "state": body["state"], "seq": row["seq"], **counter_evidence(body),
                            **verifier_test_evidence(body),
                            "started_at": starts[name], "finished_at": row["at"],
                            **({"elapsed_us": elapsed} if elapsed is not None else {})}
    if settled:
        return [check for receipt in settled["checks"] if (check := checks.get(receipt["name"]))
                and check["seq"] == receipt.get("seq") and check["state"] == receipt["state"]]
    if before_event is None:
        for check in checks.values():
            if (check["state"] == "unconfirmed" and "finished_at" not in check
                    and check_lease(writer, check["name"]).claimed()):
                check["state"] = "running"
    return list(checks.values())
