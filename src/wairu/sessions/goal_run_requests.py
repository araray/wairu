"""Queue a verified goal run for the foreground owner of a conversation."""

import json
from dataclasses import dataclass
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.journal import CoordinatorBusy, JournalConflict, UninitializedJournal
from wairu.sessions.verified_goals import GoalRevisionChanged, _goal_in

_CATEGORY = "verified-goal-run-request"


@dataclass(frozen=True)
class GoalRunRequest:
    command_id: str
    goal_id: str
    at: int
    options: dict


def _stream(workspace, session):
    return uuid5(NAMESPACE_URL, f"wairu:{_CATEGORY}:{workspace}\0{session}").hex


def _decode(value):
    body = json.loads(value)
    if type(body.get("version")) is not int or body.pop("version") != 1:
        raise JournalConflict("Unsupported verified goal run request contract")
    return body


def _tail(db, workspace, session):
    row = db.execute(
        """SELECT e.seq, e.kind, e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (_stream(workspace, session), workspace, session, _CATEGORY),
    ).fetchone()
    return (row["seq"], row["kind"], _decode(row["body"])) if row else (0, None, None)


def _event(db, workspace, session, command):
    row = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.command=?""",
        (_stream(workspace, session), workspace, session, _CATEGORY, command),
    ).fetchone()
    return _decode(row["body"]) if row else None


def _append(journal, db, workspace, session, tail, request, state, *, round_=None):
    queued = state == "queued"
    body = {"command_id": request.command_id, "goal_id": request.goal_id, "at": request.at, "state": state}
    if queued:
        body["options"] = request.options
    if round_ is not None:
        body.update(batch_id=round_["batch"], ordinal=round_["ordinal"], round_at=round_["at"])
    command = "request" if queued else "resolve"
    journal.append_in_transaction(
        db, stream=_stream(workspace, session), workspace=workspace, parent=session, category=_CATEGORY,
        expected_tail=tail, command=f"{command}/{request.command_id}", kind=f"run.{state}", body={"version": 1, **body},
    )
    return body


def _current(body, goal):
    return goal.get("id") == body["goal_id"] and goal["at"] == body["at"] and goal["state"] == "active"


def _request(body):
    return GoalRunRequest(body["command_id"], body["goal_id"], body["at"], body["options"])


def _view(body, goal):
    if body is None:
        return None
    view = {key: value for key, value in body.items() if key != "options"}
    if view["state"] == "queued" and not _current(view, goal):
        view["state"] = "superseded"
    return view


def queue_goal_run(journal, workspace, session, command_id, at, options):
    from wairu.sessions.goal_rounds import select_goal_run

    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if saved := _event(db, workspace, session, f"request/{command_id}"):
            if saved["at"] != at or saved["options"] != options:
                raise JournalConflict("This goal run command ID has different parameters")
            return _view(_event(db, workspace, session, f"resolve/{command_id}") or saved, goal)
        _, _, outcome = select_goal_run(goal, at, **options)
        if outcome:
            raise ValueError("This goal run already reached its recorded outcome. Use /goal status.")
        tail, kind, previous = _tail(db, workspace, session)
        if kind == "run.queued" and _current(previous, goal):
            raise CoordinatorBusy("A run request is already queued for this goal revision")
        request = GoalRunRequest(command_id, goal["id"], at, options)
        return _view(_append(journal, db, workspace, session, tail, request, "queued"), goal)


def goal_run_status(journal, workspace, session, command_id=None):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if command_id is None:
                _, _, body = _tail(db, workspace, session)
            else:
                body = (_event(db, workspace, session, f"resolve/{command_id}")
                        or _event(db, workspace, session, f"request/{command_id}"))
            return _view(body, _goal_in(db, workspace, session))
    except (FileNotFoundError, UninitializedJournal):
        return None


def next_goal_run(journal, workspace, session):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            _, kind, body = _tail(db, workspace, session)
            if kind == "run.queued" and _current(body, _goal_in(db, workspace, session)):
                return _request(body)
    except (FileNotFoundError, UninitializedJournal):
        pass
    return None


def admit_goal_run(journal, db, workspace, session, request, goal, round_):
    """Resolve a request in the same transaction that reserves the native round."""
    tail, kind, body = _tail(db, workspace, session)
    if kind != "run.queued" or _request(body) != request or not _current(body, goal):
        raise GoalRevisionChanged("The queued goal run changed before admission")
    _append(journal, db, workspace, session, tail, request, "admitted", round_=round_)


def withdraw_goal_run(journal, workspace, session, command_id):
    with journal.transaction(write=True) as db:
        tail, kind, body = _tail(db, workspace, session)
        goal = _goal_in(db, workspace, session)
        if saved := _event(db, workspace, session, f"resolve/{command_id}"):
            if saved["state"] == "withdrawn":
                return _view(saved, goal)
        if kind != "run.queued" or body["command_id"] != command_id or not _current(body, goal):
            raise JournalConflict("This run request is no longer waiting for the owner")
        return _append(journal, db, workspace, session, tail, _request(body), "withdrawn")


def block_goal_run(journal, workspace, session, request):
    with journal.transaction(write=True) as db:
        tail, kind, body = _tail(db, workspace, session)
        if kind == "run.queued" and _request(body) == request and _current(body, _goal_in(db, workspace, session)):
            _append(journal, db, workspace, session, tail, request, "blocked")


def parse_goal_run_control(arguments):
    parts = arguments.split()
    if not parts:
        return "status", None
    action = parts[0]
    if action not in {"status", "withdraw"}:
        return None
    if len(parts) == 1 and action == "status":
        return action, None
    if len(parts) == 2 and len(parts[1]) in (32, 36):
        try:
            return action, UUID(parts[1]).hex
        except ValueError:
            pass
    raise ValueError("Use /goal run status [ID] or /goal run withdraw ID")


def control_goal_run(journal, workspace, session, action, command_id):
    if action == "withdraw":
        return withdraw_goal_run(journal, workspace, session, command_id)
    receipt = goal_run_status(journal, workspace, session, command_id)
    if command_id is not None and receipt is None:
        raise ValueError("Unknown run request in this conversation")
    return receipt


def format_goal_run_request(receipt):
    if receipt is None:
        return "No verified goal run request."
    state = receipt["state"]
    text = f"Goal run {state} · {receipt['command_id']} · requested at {receipt['at']}"
    if state == "queued":
        return text + " · waiting for the owner"
    if state == "admitted":
        return text + f" · round {receipt['ordinal']} · batch {receipt['batch_id']}"
    return text
