"""Bounded late-answer windows and the recorded conversation's follow-up inbox."""

import json
from dataclasses import dataclass
from uuid import uuid4

from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_digest
from wairu.sessions.turn_cancellation import cancellation_requested_in
from wairu.sessions.user_questions import _find_event, now_ms, question_status, validate_answer

MAX_VISIBLE_QUESTIONS = 16


@dataclass(frozen=True)
class BackgroundFollowup:
    command_id: str
    turn_id: str
    origin: str
    question_id: str
    at: int
    text: str

    @property
    def provenance(self):
        return {"origin": self.origin, "question_id": self.question_id, "at": self.at, "command_id": self.command_id}


def install_background_questions(db):
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS protect_background_question_profile BEFORE INSERT ON events
        WHEN NEW.kind IN ('attempt.started','turn.closed')
         AND coalesce(json_extract(NEW.body,'$.question_version'),0) != 3
         AND EXISTS (SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                     AND json_extract(e.body,'$.question_version')=3)
        BEGIN SELECT RAISE(ABORT,'Background questions require a compatible owner'); END
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS coding_question_deliveries (
            position INTEGER PRIMARY KEY, workspace TEXT NOT NULL, parent TEXT NOT NULL,
            origin TEXT NOT NULL, question_id TEXT NOT NULL,
            request_seq INTEGER NOT NULL, resolution_seq INTEGER NOT NULL, deadline_ms INTEGER NOT NULL,
            withdrawn TEXT, command_id TEXT, answer TEXT, digest TEXT, followup_turn TEXT UNIQUE,
            delivery_order INTEGER, admitted INTEGER NOT NULL DEFAULT 0,
            UNIQUE (workspace,origin,question_id), UNIQUE (workspace,parent,delivery_order)
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS coding_question_open ON coding_question_deliveries(workspace,parent,position)
        WHERE command_id IS NULL AND withdrawn IS NULL
    """)


def _installed(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='coding_question_deliveries'").fetchone()


def open_answer_window(db, workspace, parent, turn, question, request_seq, resolution_seq, deadline):
    db.execute("""
        INSERT INTO coding_question_deliveries
        (workspace,parent,origin,question_id,request_seq,resolution_seq,deadline_ms) VALUES (?,?,?,?,?,?,?)
    """, (workspace, parent, turn, question, request_seq, resolution_seq, deadline))


def _window(db, workspace, turn, question):
    if _installed(db):
        return db.execute(
            "SELECT * FROM coding_question_deliveries WHERE workspace=? AND origin=? AND question_id=?",
            (workspace, turn, question),
        ).fetchone()
    return None


def _published(db, row):
    event = _find_event(db, row["origin"], "question.background.requested", row["question_id"])
    resolution = _find_event(db, row["origin"], "question.background.resolved", row["question_id"])
    if not event or not resolution or (event["seq"], resolution["seq"]) != (row["request_seq"], row["resolution_seq"]):
        raise JournalConflict("The background window lacks its original question and resolution")
    body = json.loads(resolution["body"])
    if body["state"] != "pending" or body["answer_deadline_ms"] != row["deadline_ms"]:
        raise JournalConflict("The background window differs from the admitted deadline")
    return json.loads(event["body"])


def _state(db, row):
    if row["command_id"]:
        return "admitted" if row["admitted"] else "queued"
    if row["withdrawn"]:
        return "withdrawn"
    if cancellation_requested_in(db, row["workspace"], row["origin"]) or db.execute(
        "SELECT 1 FROM events WHERE stream=? AND kind IN ('archive.requested','turn.cancelled','turn.archived') LIMIT 1",
        (row["origin"],),
    ).fetchone():
        return "interrupted"
    return "expired" if now_ms() >= row["deadline_ms"] else "open"


def _snapshot(db, row):
    state = _state(db, row)
    base = {"turn_id": row["origin"], "question_id": row["question_id"], "at": row["resolution_seq"],
            "answer_deadline_ms": row["deadline_ms"], "stage": "background", "state": state}
    if state == "open":
        return {**_published(db, row), **base}
    if row["command_id"]:
        return {**base, "command_id": row["command_id"], "followup_turn_id": row["followup_turn"]}
    if row["withdrawn"]:
        return {**base, "command_id": row["withdrawn"]}
    return base


def background_status(db, workspace, turn, question=None):
    if question and (row := _window(db, workspace, turn, question)):
        return _snapshot(db, row)
    if status := question_status(db, workspace, turn, question, background=True):
        return {**status, "stage": "foreground"}
    return None


def background_offers(db, workspace, parent, turn, active):
    def summary(status):
        return {**{field: status[field] for field in ("turn_id", "question_id", "at", "stage", "state")},
                "title": status["questions"][0]["question"].splitlines()[0][:120]}

    offers = []
    if active and (status := background_status(db, workspace, active)):
        if status["state"] in ("pending", "expiring") and "questions" in status:
            offers.append(summary(status))
    if _installed(db):
        for row in db.execute("""
            SELECT * FROM coding_question_deliveries WHERE workspace=? AND parent=?
            AND (? IS NULL OR origin=?) AND withdrawn IS NULL AND command_id IS NULL AND deadline_ms>?
            ORDER BY position
        """, (workspace, parent, turn, turn, now_ms())):
            if _state(db, row) == "open":
                if len(offers) >= MAX_VISIBLE_QUESTIONS:
                    return {"questions": offers, "has_more": True}
                offers.append(summary(_snapshot(db, row)))
    return {"questions": offers, "has_more": False}


def answer_background_question(journal, workspace, parent, turn, question, at, command_id, answer):
    from wairu.sessions.user_questions import resolve_question

    with journal.transaction(write=True) as db:
        row = _window(db, workspace, turn, question)
        if row and row["parent"] == parent and row["resolution_seq"] == at:
            validate_answer(_published(db, row), answer)
            digest = contract_digest(answer)
            if row["command_id"]:
                if (row["command_id"], row["digest"]) == (command_id, digest):
                    return _snapshot(db, row)
                raise JournalConflict("A different answer already owns the background follow-up")
            if _state(db, row) != "open":
                raise JournalConflict("The background answer window has closed")
            order = db.execute("""
                SELECT coalesce(max(delivery_order),0)+1 FROM coding_question_deliveries WHERE workspace=? AND parent=?
            """, (workspace, parent)).fetchone()[0]
            db.execute("""
                UPDATE coding_question_deliveries SET command_id=?,answer=?,digest=?,followup_turn=?,delivery_order=?
                WHERE position=?
            """, (command_id, json.dumps(answer, ensure_ascii=False), digest, uuid4().hex, order, row["position"]))
            return _snapshot(db, _window(db, workspace, turn, question))
    receipt = resolve_question(journal, workspace, turn, parent, question, at,
                               command_id=command_id, answer=answer, background=True)
    return {**receipt, "stage": "foreground"}


def withdraw_background_question(journal, workspace, parent, turn, question, at, command_id):
    with journal.transaction(write=True) as db:
        row = _window(db, workspace, turn, question)
        if not row or row["parent"] != parent or row["resolution_seq"] != at:
            raise JournalConflict("Review the current background question revision")
        if row["withdrawn"] == command_id:
            return _snapshot(db, row)
        if _state(db, row) != "open":
            raise JournalConflict("The background answer window has closed")
        db.execute("UPDATE coding_question_deliveries SET withdrawn=? WHERE position=?", (command_id, row["position"]))
        return _snapshot(db, _window(db, workspace, turn, question))


def _next(db, workspace, parent):
    return db.execute("""
        SELECT * FROM coding_question_deliveries WHERE workspace=? AND parent=?
        AND delivery_order IS NOT NULL AND admitted=0 ORDER BY delivery_order LIMIT 1
    """, (workspace, parent)).fetchone()


def _followup(db, row):
    request = _published(db, row)
    answer = json.loads(row["answer"])
    if contract_digest(answer) != row["digest"]:
        raise JournalConflict("The queued answer differs from its accepted digest")
    validate_answer(request, answer)
    items = []
    for item, entry in zip(request["questions"], answer["answers"], strict=True):
        selected = entry["answer"]
        ids = selected.get("choice_ids", [selected.get("choice_id")])
        labels = {choice["id"]: choice["label"] for choice in item["choices"]}
        items.append({"id": item["id"], "question": item["question"], "answer": selected,
                      **({"selected_labels": [labels[choice] for choice in ids]} if "text" not in selected else {})})
    payload = json.dumps({"origin_turn": row["origin"], "question_id": row["question_id"], "items": items},
                         ensure_ascii=False, separators=(",", ":"))
    return BackgroundFollowup(row["command_id"], row["followup_turn"], row["origin"], row["question_id"],
                              row["resolution_seq"], "Operator's answer to a background question:\n" + payload)


def next_background_followup(journal, workspace, parent):
    from wairu.sessions.coding_receipts import pending_interactive_in

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if _installed(db) and not pending_interactive_in(db, workspace, parent):
                if row := _next(db, workspace, parent):
                    return _followup(db, row)
    except (FileNotFoundError, UninitializedJournal):
        pass
    return None


def bind_background_followup(db, workspace, parent, turn_id, display_prompt, followup):
    row = _next(db, workspace, parent) if _installed(db) else None
    if not row or _followup(db, row) != followup or (turn_id, display_prompt) != (followup.turn_id, followup.text):
        raise JournalConflict("The queued background answer changed before admission")
    db.execute("UPDATE coding_question_deliveries SET admitted=1 WHERE position=?", (row["position"],))


def verify_background_followup(db, workspace, parent, turn, display_prompt, provenance):
    row = _window(db, workspace, provenance["origin"], provenance["question_id"])
    if not row or not row["admitted"] or row["parent"] != parent or row["followup_turn"] != turn:
        raise JournalConflict("The admitted follow-up lacks its original background answer")
    followup = _followup(db, row)
    if followup.provenance != provenance or followup.text != display_prompt:
        raise JournalConflict("The admitted background answer differs from its source")
