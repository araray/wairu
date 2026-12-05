"""Owner-appointed, versioned electorates for future polls of a closed council."""

from __future__ import annotations

import json
import re
from uuid import UUID

from wairu.sessions.coordination_roles import recorded_role_selector
from wairu.sessions.journal import JournalConflict, contract_digest

_SCHEMA = "wairu.council.workgroup.v1"
_CATEGORY = "council-workgroup"
_REVISION = "workgroup.appointed"
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.ASCII)


def require_name(name: str, subject: str) -> None:
    if len(name) > 64 or not _NAME.fullmatch(name):
        raise ValueError(f"Use a lowercase {subject} name with letters, digits and single hyphens")


def parent_seats(opened: dict):
    from wairu.sessions.council import Seat

    if pinned := opened.get("pinned_seats"):
        return [Seat.from_record(row) for row in pinned]
    roster = []
    for row in opened["roster"]:
        route = row["target"]
        if not route.startswith("pool:"):
            route = route.replace(":", "/", 1)
        roster.append(Seat.from_spec(f"{row['seat']}={route}"))
    return roster


def parent_roles(opened: dict, names) -> dict[str, str]:
    return {name: recorded_role_selector(role) for name, role in opened.get("voter_roles", {}).items() if name in names}


def _identity(parent: str, name: str) -> str:
    return contract_digest({"schema": _SCHEMA, "parent": parent, "name": name})[:32]


def reference(group: dict) -> dict:
    return {key: group[key] for key in ("id", "name", "revision", "sha256")}


def prepare_workgroup(journal, workspace, parent, name, members, invitations, budget, expected_revision):
    from wairu.sessions.council import Seat

    parent = UUID(parent).hex
    require_name(name, "workgroup")
    with journal.transaction() as db:
        db.execute("BEGIN")
        opened = _closed_opening(db, workspace, parent)
        if expected_revision and budget is None:
            budget = _get(db, workspace, parent, name, expected_revision)["budget"]
    roster = parent_seats(opened)
    inherited_names = {seat.name for seat in roster}
    invited = [Seat.from_spec(spec) for spec in invitations]
    selected = set(members)
    invited_names = {seat.name for seat in invited}
    if selected - inherited_names:
        raise ValueError("Each --member must name a voter from the parent council")
    if len(selected) != len(members) or len(invited_names) != len(invited) or invited_names & inherited_names:
        raise ValueError("Workgroup seats must be distinct, and each invite needs a name unused in the parent")
    if not 2 <= len(selected) + len(invited) <= 16:
        raise ValueError("Appoint between 2 and 16 voting seats")
    inherited = [seat for seat in roster if seat.name in selected]
    budget = budget or opened.get("budget_id")
    guarded = bool(opened.get("transport")) or any(seat.pool_name for seat in (*inherited, *invited))
    if guarded and not budget:
        raise ValueError("Workgroup pools and guarded routes require a shared budget")
    return {
        "schema": _SCHEMA, "id": _identity(parent, name), "parent": parent, "name": name,
        "members": [seat.name for seat in inherited], "invited": [seat.name for seat in invited],
        "roles": parent_roles(opened, selected), "budget": budget, "guarded_stream": guarded,
        "seat_seconds": opened.get("seat_seconds", 120),
    }, inherited, invited


def _closed_opening(db, workspace: str, parent: str) -> dict:
    row = db.execute(
        "SELECT opening.body FROM streams AS stream "
        "JOIN events AS opening ON opening.stream=stream.id AND opening.seq=1 AND opening.kind='council.opened' "
        "JOIN events AS tip ON tip.stream=stream.id AND tip.seq=stream.tail AND tip.kind='council.closed' "
        "WHERE stream.workspace=? AND stream.category='council' AND stream.id=? AND EXISTS "
        "(SELECT 1 FROM events WHERE stream=stream.id AND kind='round.sealed')",
        (workspace, parent),
    ).fetchone()
    if row is None:
        raise ValueError("A workgroup needs a closed parent council with a sealed round in this workspace")
    return json.loads(row["body"])


def _snapshot(row) -> dict:
    saved = json.loads(row["body"])
    if (
        saved.get("schema") != _SCHEMA or saved["id"] != _identity(saved["parent"], saved["name"])
        or saved["revision"] != row["seq"]
        or saved["sha256"] != contract_digest({key: value for key, value in saved.items() if key != "sha256"})
    ):
        raise ValueError("Saved council workgroup failed verification")
    return saved


def _get(db, workspace: str, parent: str, name: str, revision: int | None = None) -> dict:
    row = db.execute(
        "SELECT event.seq, event.body FROM streams AS stream JOIN events AS event ON event.stream=stream.id "
        "AND event.seq=COALESCE(?, stream.tail) AND event.kind=? "
        "WHERE stream.workspace=? AND stream.parent=? AND stream.category=? AND stream.id=?",
        (revision, _REVISION, workspace, parent, _CATEGORY, _identity(parent, name)),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown workgroup revision in this parent council")
    saved = _snapshot(row)
    if saved["parent"] != parent or saved["name"] != name:
        raise ValueError("Saved workgroup does not match its council scope")
    return saved


def save_workgroup(journal, workspace, draft, seats, roles, expected_revision: int) -> dict:
    projection = {**draft, "seats": [seat.record() for seat in seats], "roles": roles, "revision": expected_revision + 1}
    snapshot = {**projection, "sha256": contract_digest(projection)}
    parent = draft["parent"]
    with journal.transaction(write=True) as db:
        _closed_opening(db, workspace, parent)
        try:
            journal.append_in_transaction(
                db, stream=draft["id"], workspace=workspace, parent=parent, category=_CATEGORY,
                expected_tail=expected_revision, command=f"appoint/{snapshot['sha256']}", kind=_REVISION, body=snapshot,
            )
        except JournalConflict as exc:
            raise ValueError("Workgroup changed. Read its current revision with council workgroups before editing.") from exc
    return snapshot


def read_workgroups(journal, workspace: str, parent: str, name: str | None = None, revision: int | None = None):
    parent = UUID(parent).hex
    if name is not None:
        require_name(name, "workgroup")
    elif revision is not None:
        raise ValueError("Name a workgroup to inspect a specific revision")
    with journal.transaction() as db:
        db.execute("BEGIN")
        _closed_opening(db, workspace, parent)
        if name is not None:
            return _get(db, workspace, parent, name, revision)
        rows = db.execute(
            "SELECT event.seq, event.body FROM streams AS stream JOIN events AS event ON event.stream=stream.id "
            "AND event.seq=stream.tail AND event.kind=? WHERE stream.workspace=? AND stream.parent=? AND stream.category=? "
            "ORDER BY json_extract(event.body,'$.name')",
            (_REVISION, workspace, parent, _CATEGORY),
        )
        return [_snapshot(row) for row in rows]


def require_current_workgroup(db, workspace: str, parent: str, expected: dict) -> dict:
    group = _get(db, workspace, parent, expected["name"])
    if reference(group) != expected:
        raise ValueError("The workgroup changed before the poll opened. Preview the poll again.")
    return group
