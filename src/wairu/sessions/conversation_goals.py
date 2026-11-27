"""Run a plain-language objective through bounded native conversation turns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.required_check import required_check_failed

ROUNDS_PER_RUN = 4
MAX_OBJECTIVE_BYTES = 4096
MAX_UPCOMING_GOALS = 32
_CATEGORY = "conversation-goal"
_QUEUE = "conversation-goal-queue"
_READY = "GOAL_READY_FOR_REVIEW"


@dataclass(frozen=True)
class GoalRound:
    turn_id: str
    text: str
    goal_id: str
    ordinal: int
    at: int


def _objective(text):
    if not text.strip() or "\0" in text or len(text.encode()) > MAX_OBJECTIVE_BYTES:
        raise ValueError("Enter a goal with 1 to 4,096 UTF-8 bytes.")
    return text.strip()


def _new_goal(identifier, objective):
    return {"id": identifier, "objective": objective, "resumed_at_round": 0, "rounds": 0,
            "limit": ROUNDS_PER_RUN, "turn": None, "state": "active"}


def _open(goal):
    return bool(goal and goal["state"] in {"active", "paused"})


def parse_upcoming_goal(arguments):
    arguments = arguments.strip()
    words = arguments.split(maxsplit=2)
    if not words or words == ["list"] or words == ["manage"]:
        return "list", None, None
    action = words[0]
    if action == "start" and len(words) == 1:
        return "start", None, None
    if action == "remove" and len(words) == 2:
        return action, words[1], None
    if action in {"edit", "move"} and len(words) == 3:
        return action, words[1], words[2]
    if action in {"list", "manage", "start", "remove", "edit", "move"}:
        raise ValueError("Use /goal next [list|manage|start|remove ID|edit ID TEXT|move ID POSITION].")
    return "add", None, arguments[2:].lstrip() if action == "--" else arguments


class ConversationGoal:
    def __init__(self, journal, workspace, parent):
        self.journal, self.workspace, self.parent = journal, workspace, parent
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
                return (self._snapshot(db, self.queue_stream, _QUEUE) or {}).get("entries", [])
        except (FileNotFoundError, UninitializedJournal):
            return []

    def _write_queue(self, db, queue, entries, action):
        revision = queue["at"] if queue else 0
        self.journal.append_in_transaction(
            db, stream=self.queue_stream, workspace=self.workspace, parent=self.parent, category=_QUEUE,
            expected_tail=revision, command=f"{action}/{revision + 1}", kind=f"queue.{action}",
            body={"version": 1, "entries": entries},
        )

    def _promote(self, db, previous, queue, entries):
        first, *waiting = entries
        goal = self._write(db, previous, "promote", **_new_goal(first["id"], first["objective"]))
        self._write_queue(db, queue, waiting, "promote")
        return waiting, goal

    def change_upcoming(self, action, selector=None, value=None, *, can_start=True, expected=None):
        with self.journal.transaction(write=True) as db:
            previous = self._read(db)
            queue = self._snapshot(db, self.queue_stream, _QUEUE)
            entries = queue["entries"] if queue else []
            if expected is not None and entries != expected:
                raise JournalConflict("The upcoming goals changed. Review the updated queue and try again.")
            if action in {"add", "start"}:
                idle = (can_start and not _open(previous)
                        and not pending_interactive_in(db, self.workspace, self.parent))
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

    def _phase(self, goal, turn):
        if goal["state"] != "active":
            return goal["state"]
        if turn is not None:
            if turn.cancelled or turn.archived or (
                turn.closed and (turn.closed.get("tool_stop") or turn.closed.get("output_truncated")
                                 or required_check_failed(turn.closed.get("required_check")))
            ):
                return "stopped"
            if turn.closed is None:
                return "pending"
            response = turn.closed.get("response")
            if isinstance(response, str) and response.rstrip().splitlines()[-1:] == [_READY]:
                return "review"
        return "limit" if goal["rounds"] >= goal["limit"] else "active"

    def read(self):
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                goal = self._read(db)
                return {**goal, "phase": self._phase(goal, self._latest(db, goal))} if goal else None
        except (FileNotFoundError, UninitializedJournal):
            return None

    def control(self, action, objective="", *, promote=True):
        with self.journal.transaction(write=True) as db:
            previous = self._read(db)
            if action in {"start", "resume", "complete"} and (
                pending := pending_interactive_in(db, self.workspace, self.parent)
            ):
                raise ValueError(f"Recover recorded turn {pending} before advancing the goal.")
            if action == "start":
                if _open(previous):
                    raise ValueError("Complete or cancel the current conversation goal first.")
                return self._write(db, previous, action, **_new_goal(uuid4().hex, _objective(objective)))
            if not _open(previous):
                raise ValueError("There is no open conversation goal.")
            body = {key: value for key, value in previous.items() if key != "at"}
            if action == "resume":
                body.update(state="active", resumed_at_round=previous["rounds"],
                            limit=previous["rounds"] + ROUNDS_PER_RUN)
            elif action == "pause":
                body["state"] = "paused"
            elif action == "cancel":
                body["state"] = "cancelled"
            elif action == "complete":
                turn = self._latest(db, previous)
                if (not turn or not turn.closed or turn.closed.get("tool_stop") or turn.closed.get("output_truncated")
                        or required_check_failed(turn.closed.get("required_check"))):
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
        phase = self._phase(goal, self._latest(db, goal))
        if phase == "pending" or (phase != "active" and goal["resumed_at_round"] != goal["rounds"]):
            return None
        ordinal = goal["rounds"] + 1
        text = (
            f"Work on this goal:\n{goal['objective']}\n\n"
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
                    and not pending_interactive_in(db, self.workspace, self.parent)):
                return self._next(db, goal)
        return None

    def bind(self, db, round_, turn_id, display_prompt):
        goal = self._read(db)
        if self._next(db, goal) != round_ or (round_.turn_id, round_.text) != (turn_id, display_prompt):
            raise JournalConflict("The conversation goal changed before the round opened.")
        body = {key: value for key, value in goal.items() if key != "at"}
        self._write(db, goal, "round", **{**body, "rounds": round_.ordinal, "turn": turn_id})


def format_conversation_goal(goal, *, armed):
    if goal is None:
        return "No conversation goal."
    phase = goal.get("phase", goal["state"])
    label = {
        "active": "running" if armed else "ready to resume",
        "pending": "round open",
        "review": "ready for your review",
        "stopped": "stopped after an interrupted round",
        "limit": "round limit reached",
    }.get(phase, phase)
    objective = "".join(char if char.isprintable() or char == "\n" else " " for char in goal["objective"])
    return f"Conversation goal · {label} · {goal['rounds']}/{goal['limit']} rounds\n{objective}"


def format_upcoming_goals(entries):
    if not entries:
        return "No queued goals. Use /goal next OBJECTIVE."
    lines = ["Upcoming conversation goals"]
    for index, entry in enumerate(entries, 1):
        objective = "".join(char if char.isprintable() else " " for char in entry["objective"])
        lines.append(f"{index}. {entry['id'][:8]} · {objective}")
    lines.append("/goal next edit ID TEXT · move ID POSITION · remove ID · start")
    return "\n".join(lines)
