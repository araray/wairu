"""Run a plain-language objective through bounded native conversation turns."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.required_check import required_check_failed

ROUNDS_PER_RUN = 4
_MAX_EXACT_ROUND_COUNT = (1 << 53) - 1
MAX_OBJECTIVE_BYTES = 4096
MAX_UPCOMING_GOALS = 32
_CATEGORY = "conversation-goal"
_QUEUE = "conversation-goal-queue"
_READY = "GOAL_READY_FOR_REVIEW"
_PENDING_OUTCOMES = frozenset({"open", "approval", "model_reply_pending", "context_recovery"})
_SETTLED_OUTCOMES = frozenset({"settled", "review"})
GOAL_ROUND_LABELS = {
    "open": "Recorded turn open",
    "approval": "Tool approval pending",
    "model_reply_pending": "Model reply awaiting a verified receipt",
    "context_recovery": "Context recovery needed",
    "archived": "Turn archived",
    "cancelled": "Turn cancelled",
    "verification_unsatisfied": "Required verification did not pass",
    "output_truncated": "Response truncated",
    "tool_loop_stopped": "Tool loop stopped",
    "settled": "Turn settled",
    "review": "Evidence ready for review",
}


@dataclass(frozen=True)
class GoalRound:
    turn_id: str
    text: str
    goal_id: str
    ordinal: int
    at: int
    queued: bool = False
    initial_limit: int | None = None


def _objective(text):
    if not text.strip() or "\0" in text or len(text.encode()) > MAX_OBJECTIVE_BYTES:
        raise ValueError("Enter a goal with 1 to 4,096 UTF-8 bytes.")
    return text.strip()


def _validate_round_count(value, name):
    if type(value) is not int or not 1 <= value <= _MAX_EXACT_ROUND_COUNT:
        raise ValueError(f"{name} must be a positive integer up to {_MAX_EXACT_ROUND_COUNT}.")
    return value


def parse_conversation_goal_rounds(arguments):
    """Pull an optional round count from the start without re-parsing the objective."""
    fields = arguments.split(maxsplit=2)
    if not fields:
        return None, arguments
    flag, separator, number = fields[0].partition("=")
    if flag != "--rounds":
        return None, arguments
    if separator:
        remaining = arguments.split(maxsplit=1)[1:]
        objective = remaining[0] if remaining else ""
    else:
        number = fields[1] if len(fields) > 1 else ""
        objective = fields[2] if len(fields) == 3 else ""
    if not number.isascii() or not number.isdecimal() or len(number) > len(str(_MAX_EXACT_ROUND_COUNT)):
        raise ValueError("Supply a positive integer for --rounds.")
    return _validate_round_count(int(number), "--rounds"), objective


def _new_goal(identifier, objective, rounds):
    return {"id": identifier, "objective": objective, "resumed_at_round": 0, "rounds": 0,
            "limit": rounds, "turn": None, "state": "active"}


def _open(goal):
    return bool(goal and goal["state"] in {"active", "paused"})


def _round_outcome(turn):
    if turn is None:
        return None
    if turn.archived:
        return "archived"
    if turn.cancelled:
        return "cancelled"
    if turn.closed is None:
        if next(turn.pending_approval_requests(), None):
            return "approval"
        if turn.context_retry_stop:
            return "context_recovery"
        return "model_reply_pending" if turn.inflight is not None else "open"
    if required_check_failed(turn.closed.get("required_check")):
        return "verification_unsatisfied"
    if turn.closed.get("output_truncated"):
        return "output_truncated"
    if turn.closed.get("tool_stop"):
        return "tool_loop_stopped"
    response = turn.closed.get("response")
    if isinstance(response, str) and response.rstrip().splitlines()[-1:] == [_READY]:
        return "review"
    return "settled"


def parse_upcoming_goal(arguments):
    arguments = arguments.strip()
    words = arguments.split(maxsplit=2)
    if not words or words == ["list"] or words == ["manage"]:
        return "list", None, None
    action = words[0]
    if action == "start" and len(words) == 1:
        return "start", None, None
    if action == "withdraw" and len(words) == 1:
        return "withdraw", None, None
    if action == "remove" and len(words) == 2:
        return action, words[1], None
    if action in {"edit", "move"} and len(words) == 3:
        return action, words[1], words[2]
    if action in {"list", "manage", "start", "withdraw", "remove", "edit", "move"}:
        raise ValueError("Use /goal next [list|manage|start|withdraw|remove ID|edit ID TEXT|move ID POSITION].")
    return "add", None, arguments[2:].lstrip() if action == "--" else arguments


class ConversationGoal:
    def __init__(self, journal, workspace, parent, *, rounds_per_run=ROUNDS_PER_RUN):
        self.journal, self.workspace, self.parent = journal, workspace, parent
        self.rounds_per_run = rounds_per_run
        self.stream = uuid5(NAMESPACE_URL, f"wairu:{_CATEGORY}:{workspace}\0{parent}").hex
        self.queue_stream = uuid5(NAMESPACE_URL, f"wairu:{_QUEUE}:{workspace}\0{parent}").hex

    def _read(self, db):
        return self._snapshot(db, self.stream, _CATEGORY)

    def _snapshot(self, db, stream, category):
        row = db.execute(
            """SELECT e.seq, e.body FROM streams s
               JOIN events e ON e.stream=s.id AND e.seq=s.tail
               WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
            (stream, self.workspace, self.parent, category),
        ).fetchone()
        if row is None:
            return None
        body = json.loads(row["body"])
        if body.pop("version", None) != 1:
            raise JournalConflict("Unsupported conversation goal version")
        return {**body, "at": row["seq"]}

    def _write(self, db, previous, action, **body):
        revision = previous["at"] if previous else 0
        at = self.journal.append_in_transaction(
            db, stream=self.stream, workspace=self.workspace, parent=self.parent, category=_CATEGORY,
            expected_tail=revision, command=f"{action}/{revision+1}", kind=f"goal.{action}",
            body={"version": 1, **body},
        )
        return {**body, "at": at}

    def upcoming(self):
        try:
            with self.journal.transaction() as db:
                return self._queue(db)["entries"]
        except (FileNotFoundError, UninitializedJournal):
            return []

    def _write_queue(self, db, queue, entries, action, *, start_requested=False):
        revision = queue["at"] if queue else 0
        self.journal.append_in_transaction(
            db, stream=self.queue_stream, workspace=self.workspace, parent=self.parent, category=_QUEUE,
            expected_tail=revision, command=f"{action}/{revision + 1}", kind=f"queue.{action}",
            body={"version": 1, "entries": entries, **({"start_requested": True} if start_requested else {})},
        )

    def _queue(self, db):
        return self._snapshot(db, self.queue_stream, _QUEUE) or {"at": 0, "entries": []}

    def _view(self, db):
        queue = self._queue(db)
        return {"at": queue["at"], "entries": queue["entries"],
                "start_requested": queue.get("start_requested", False),
                "goal": self._project(db)}

    def queue_view(self):
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                return self._view(db)
        except (FileNotFoundError, UninitializedJournal):
            return {"at": 0, "entries": [], "start_requested": False, "goal": None}

    def change_attached(self, action, selector, value, *, at):
        with self.journal.transaction(write=True) as db:
            queue = self._queue(db)
            if at != queue["at"]:
                raise JournalConflict("The upcoming goals changed. Review the updated queue and try again.")
            if action == "start":
                if _open(self._read(db)):
                    raise ValueError("Complete or cancel the current conversation goal first.")
                if not queue["entries"]:
                    raise ValueError("There are no queued goals.")
                if not queue.get("start_requested"):
                    self._write_queue(db, queue, queue["entries"], "request", start_requested=True)
            else:
                self._change_upcoming(db, queue, action, selector, value, can_start=False)
            return self._view(db)

    def _run_round_count(self, override=None):
        if override is not None:
            return _validate_round_count(override, "--rounds")
        return _validate_round_count(self.rounds_per_run, "[wairu.goals].conversation_rounds_per_run")

    def _promote(self, db, previous, queue, entries, *, rounds=None):
        first, *waiting = entries
        initial = _new_goal(first["id"], first["objective"], self._run_round_count(rounds))
        goal = self._write(db, previous, "promote", **initial)
        self._write_queue(db, queue, waiting, "promote")
        return waiting, goal

    def change_upcoming(self, action, selector=None, value=None, *, can_start=True, expected=None):
        with self.journal.transaction(write=True) as db:
            queue = self._queue(db)
            if expected is not None and queue["entries"] != expected:
                raise JournalConflict("The upcoming goals changed. Review the updated queue and try again.")
            return self._change_upcoming(db, queue, action, selector, value, can_start=can_start)

    def _change_upcoming(self, db, queue, action, selector, value, *, can_start):
        entries = queue["entries"]
        if queue.get("start_requested"):
            if action != "withdraw":
                raise ValueError("Withdraw the pending start with /goal next withdraw before changing the queue.")
            self._write_queue(db, queue, entries, action)
            return entries, None
        if action == "withdraw":
            raise ValueError("There is no pending goal start to withdraw.")
        if action in {"add", "start"}:
            previous = self._read(db)
            idle = (can_start and not _open(previous)
                    and not pending_interactive_in(db, self.workspace, self.parent, include_darwin=True))
            if action == "start":
                if not entries:
                    raise ValueError("There are no queued goals.")
                if not idle:
                    raise ValueError("Settle the current goal or turn and use an ordinary text conversation first.")
                return self._promote(db, previous, queue, entries)
            if len(entries) >= MAX_UPCOMING_GOALS:
                raise ValueError(f"Queue up to {MAX_UPCOMING_GOALS} goals.")
            entries.append({"id": uuid4().hex, "objective": _objective(value)})
            if idle and (previous is None or previous["state"] == "completed"):
                return self._promote(db, previous, queue, entries)
        else:
            matches = [index for index, entry in enumerate(entries) if selector and entry["id"].startswith(selector)]
            if len(matches) != 1:
                raise ValueError("Choose one queued goal ID from /goal next list.")
            index = matches[0]
            if action == "edit":
                entries[index] = {**entries[index], "objective": _objective(value)}
            elif action == "move":
                if not value.isascii() or not value.isdecimal() or len(value) > 2 or not 1 <= int(value) <= len(entries):
                    raise ValueError(f"Choose a position from 1 to {len(entries)}.")
                entries.insert(int(value) - 1, entries.pop(index))
            elif action == "remove":
                entries.pop(index)
            else:
                raise ValueError("Unknown upcoming goal action")
        self._write_queue(db, queue, entries, action)
        return entries, None

    def _latest(self, db, goal):
        if goal["turn"] is None:
            return None
        turn = CodingReceipts(self.journal, self.workspace, goal["turn"], parent=self.parent)
        turn.load_in(db)
        if turn.opened.get("goal_round") != {"goal_id": goal["id"], "ordinal": goal["rounds"]}:
            raise JournalConflict("The goal round no longer matches its recorded turn")
        return turn

    def _phase(self, goal, outcome):
        if goal["state"] != "active":
            return goal["state"]
        if outcome in _PENDING_OUTCOMES:
            return "pending"
        if outcome and goal["resumed_at_round"] != goal["rounds"]:
            if outcome == "review":
                return "review"
            if outcome not in _SETTLED_OUTCOMES:
                return "stopped"
        return "limit" if goal["rounds"] >= goal["limit"] else "active"

    def _project(self, db):
        goal = self._read(db)
        if goal is None:
            return None
        turn = self._latest(db, goal)
        outcome = _round_outcome(turn)
        view = {**goal, "phase": self._phase(goal, outcome)}
        if turn is not None:
            view["last_round"] = {"turn_id": turn.id, "ordinal": goal["rounds"], "at": turn.tail, "outcome": outcome}
        if _open(goal) or outcome in _PENDING_OUTCOMES:
            pending = pending_interactive_in(db, self.workspace, self.parent, include_darwin=True)
            if pending:
                view["waiting_turn"] = pending
        return view

    def read(self):
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                return self._project(db)
        except (FileNotFoundError, UninitializedJournal):
            return None

    def control(self, action, objective="", *, promote=True, rounds=None):
        with self.journal.transaction(write=True) as db:
            previous = self._read(db)
            if action in {"start", "resume", "complete"} and (
                pending := pending_interactive_in(db, self.workspace, self.parent, include_darwin=True)
            ):
                raise ValueError(f"Recover recorded turn {pending} before advancing the goal.")
            if action == "start":
                if _open(previous):
                    raise ValueError("Complete or cancel the current conversation goal first.")
                if self._queue(db).get("start_requested"):
                    raise ValueError("Withdraw the pending start with /goal next withdraw before opening another goal.")
                initial = _new_goal(uuid4().hex, _objective(objective), self._run_round_count(rounds))
                return self._write(db, previous, action, **initial)
            if not _open(previous):
                raise ValueError("There is no open conversation goal.")
            body = {key: value for key, value in previous.items() if key != "at"}
            if action == "resume":
                admitted = previous["rounds"]
                limit = _validate_round_count(admitted + self._run_round_count(rounds), "Total authorized rounds")
                body.update(state="active", resumed_at_round=admitted, limit=limit)
            elif action == "pause":
                body["state"] = "paused"
            elif action == "cancel":
                body["state"] = "cancelled"
            elif action == "complete":
                if _round_outcome(self._latest(db, previous)) not in _SETTLED_OUTCOMES:
                    raise ValueError("Complete the goal after reviewing a settled round.")
                body["state"] = "completed"
            else:
                raise ValueError("Unknown conversation goal action")
            goal = self._write(db, previous, action, **body)
            if action == "complete" and promote:
                queue = self._snapshot(db, self.queue_stream, _QUEUE)
                if queue and queue["entries"]:
                    _, promoted = self._promote(db, goal, queue, queue["entries"])
                    return {**promoted, "promoted": True}
            return goal

    def _next(self, db, goal):
        if not goal or goal["state"] != "active" or goal["rounds"] >= goal["limit"]:
            return None
        if self._phase(goal, _round_outcome(self._latest(db, goal))) != "active":
            return None
        ordinal = goal["rounds"] + 1
        text = (
            f"Work on this goal:\n{goal['objective']}\n\n"
            f"This is round {ordinal} of {goal['limit']} authorized rounds. "
            "Use the conversation and check the actual results. Make the next useful change or verification. "
            "If the objective is ready for the owner's review, summarize the evidence and end with "
            f"{_READY} on its own line. Otherwise report remaining work."
        )
        turn_id = uuid5(NAMESPACE_URL, f"wairu:goal-round:{goal['id']}:{ordinal}").hex
        return GoalRound(turn_id, text, goal["id"], ordinal, goal["at"])

    def next_round(self, goal_id):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            goal = self._read(db)
            if (goal and goal["id"] == goal_id
                    and not pending_interactive_in(db, self.workspace, self.parent, include_darwin=True)):
                return self._next(db, goal)
        return None

    def _queued_round(self, db, queue, previous, *, rounds=None):
        from wairu.sessions.turn_submissions import queued_submission_in

        if (not queue.get("start_requested") or _open(previous)
                or queued_submission_in(db, self.workspace, self.parent)):
            return None
        first = queue["entries"][0]
        limit = self._run_round_count(rounds)
        goal = {**_new_goal(first["id"], first["objective"], limit), "at": queue["at"]}
        turn_id = uuid5(NAMESPACE_URL, f"wairu:queued-goal-round:{first['id']}:{queue['at']}").hex
        return replace(self._next(db, goal), turn_id=turn_id, queued=True, initial_limit=limit)

    def next_queued_round(self):
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                queue = self._queue(db)
                if queue.get("start_requested") and not pending_interactive_in(
                    db, self.workspace, self.parent, include_darwin=True,
                ):
                    return self._queued_round(db, queue, self._read(db))
        except (FileNotFoundError, UninitializedJournal):
            return None
        return None

    def bind(self, db, round_, turn_id, display_prompt):
        goal = self._read(db)
        if round_.queued:
            queue = self._queue(db)
            candidate = self._queued_round(db, queue, goal, rounds=round_.initial_limit)
        else:
            candidate = self._next(db, goal)
        if candidate != round_ or (round_.turn_id, round_.text) != (turn_id, display_prompt):
            raise JournalConflict("The conversation goal changed before the round opened.")
        if round_.queued:
            _, goal = self._promote(db, goal, queue, queue["entries"], rounds=round_.initial_limit)
        body = {key: value for key, value in goal.items() if key != "at"}
        self._write(db, goal, "round", **{**body, "rounds": round_.ordinal, "turn": turn_id})


def format_conversation_goal(goal, *, armed):
    if goal is None:
        return "No conversation goal."
    phase = goal.get("phase", goal["state"])
    waiting = goal.get("waiting_turn")
    active_label = "active" if armed is None else "running" if armed else "ready to resume"
    label = {
        "active": "waiting for a recorded turn" if waiting else active_label,
        "pending": "round open",
        "review": "ready for your review",
        "stopped": "stopped after the last round",
        "limit": "round limit reached",
    }.get(phase, phase)
    objective = "".join(char if char.isprintable() or char == "\n" else " " for char in goal["objective"])
    lines = [f"Conversation goal · {label} · {goal['rounds']}/{goal['limit']} rounds", objective]
    last = goal.get("last_round")
    if last:
        outcome = GOAL_ROUND_LABELS[last["outcome"]]
        lines.append(f"Round {last['ordinal']} · {outcome} · turn {last['turn_id']}")
    use = "In the owner terminal, use" if armed is None else "Use"
    if waiting:
        if not last or waiting != last["turn_id"]:
            lines.append(f"Waiting for recorded turn {waiting}.")
        lines.append(f"{use} /recovery to inspect the open turn.")
    elif phase in {"limit", "stopped"}:
        if phase == "stopped" and last:
            lines.append(f"Inspect the saved outcome with wairu turn show {last['turn_id']}.")
        lines.append(f"{use} /goal resume or /goal resume --rounds N to authorize more rounds.")
    elif phase == "review":
        lines.append(f"{use} /goal complete after reviewing the result, or /goal resume to continue.")
    return "\n".join(lines)


def format_upcoming_goals(entries, *, start_requested=False):
    if not entries:
        return "No queued goals. Use /goal next OBJECTIVE."
    lines = ["Upcoming conversation goals"]
    for index, entry in enumerate(entries, 1):
        objective = "".join(char if char.isprintable() else " " for char in entry["objective"])
        lines.append(f"{index}. {entry['id'][:8]} · {objective}")
    if start_requested:
        lines.append("Start requested · waiting for the owner · /goal next withdraw")
    else:
        lines.append("/goal next edit ID TEXT · move ID POSITION · remove ID · start")
    return "\n".join(lines)
