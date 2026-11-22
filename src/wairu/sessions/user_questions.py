"""Single native questions with journaled answers and deadlines."""

import asyncio
import json
import time
from contextlib import suppress
from uuid import uuid4

from jsonschema import Draft202012Validator

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.turn_cancellation import cancel_target

QUESTION_TOOL_NAME = "ask_user_question"
DEFAULT_TIMEOUT = 300
ANSWER_BYTES = 4096


def _host_only(**arguments):
    raise RuntimeError("Questions require a recorded interactive owner")


QUESTION_TOOL = ToolDefinition(
    name=QUESTION_TOOL_NAME,
    description=("Ask the operator one blocking question when their input is essential. Offer labeled choices "
                 "or allow free text. Use choice IDs to interpret the answer. Wait for the returned result. "
                 "A timeout means no answer was given."),
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string", "minLength": 1, "maxLength": 2048},
            "choices": {
                "type": "array", "minItems": 2, "maxItems": 8,
                "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$"},
                        "label": {"type": "string", "minLength": 1, "maxLength": 160},
                        "description": {"type": "string", "maxLength": 512},
                    },
                    "required": ["id", "label"],
                },
            },
            "allow_text": {"type": "boolean"},
            "timeout_seconds": {"type": "integer", "minimum": 5, "maximum": 3600},
        },
        "required": ["question"],
        "additionalProperties": False,
    },
    handler=_host_only,
    exclusive=True,
)
_VALIDATE_QUESTION = Draft202012Validator(QUESTION_TOOL.parameters)


def now_ms():
    return time.time_ns() // 1_000_000


def question_spec(arguments):
    if not _VALIDATE_QUESTION.is_valid(arguments):
        raise ValueError("Invalid question schema")
    choices = arguments.get("choices", [])
    allow_text = arguments.get("allow_text", not choices)
    if not choices and not allow_text:
        raise ValueError("Supply choices or allow a free-text answer")
    if len({choice["id"] for choice in choices}) != len(choices):
        raise ValueError("Question choices must have distinct IDs")
    question = arguments["question"]
    text_fields = [question]
    for choice in choices:
        text_fields.extend((choice["label"], choice.get("description", "")))
    if (
        not question.strip() or any(not choice["label"].strip() for choice in choices)
        or any(not char.isprintable() and char != "\n" for field in text_fields for char in field)
        or any("\n" in choice["id"] or "\n" in choice["label"] for choice in choices)
        or sum(len(field.encode()) for field in text_fields) > 8192
    ):
        raise ValueError("Question and choice text must be printable and fit within 8192 UTF-8 bytes")
    return {"question": question, "choices": choices, "allow_text": allow_text,
            "timeout_seconds": arguments.get("timeout_seconds", DEFAULT_TIMEOUT)}


def question_request(turn_id, step, call, spec, opened_at):
    identity = {"turn_id": turn_id, "step": step, "call_id": call["id"]}
    return {**identity, "question_id": contract_digest(identity), **spec,
            "opened_at_ms": opened_at, "deadline_ms": opened_at + spec["timeout_seconds"] * 1000}


def validate_answer(request, answer):
    if not isinstance(answer, dict):
        raise ValueError("Supply a choice ID or a text answer")
    if set(answer) == {"choice_id"}:
        if any(answer["choice_id"] == choice["id"] for choice in request["choices"]):
            return
        raise ValueError("Choice ID is not among the published options")
    if set(answer) == {"text"} and request["allow_text"]:
        text = answer["text"]
        if isinstance(text, str) and text.strip() and "\x00" not in text and len(text.encode()) <= ANSWER_BYTES:
            return
        raise ValueError("Supply a nonblank answer of at most 4096 UTF-8 bytes")
    raise ValueError("This question requires one of its published choice IDs")


def _receipt(turn_id, question_id, revision, body, sequence):
    return {"turn_id": turn_id, "question_id": question_id, "at": revision, "state": body["state"],
            "sequence": sequence, **({"command_id": body["command_id"]} if "command_id" in body else {})}


def _find_event(db, turn_id, kind, question_id=None):
    return db.execute(
        "SELECT seq,body FROM events WHERE stream=? AND kind=? "
        "AND (? IS NULL OR json_extract(body,'$.question_id')=?) ORDER BY seq DESC LIMIT 1",
        (turn_id, kind, question_id, question_id),
    ).fetchone()


def question_status(db, workspace, turn_id, question_id=None):
    if not turn_id or (request := _find_event(db, turn_id, "question.requested", question_id)) is None:
        return None
    body = json.loads(request["body"])
    revision, question_id = request["seq"], body["question_id"]
    if resolved := _find_event(db, turn_id, "question.resolved", question_id):
        return _receipt(turn_id, question_id, revision, json.loads(resolved["body"]), resolved["seq"])
    ready = cancel_target(db, workspace, turn_id)["state"] == "ready"
    state = "interrupted" if not ready else "expiring" if now_ms() >= body["deadline_ms"] else "pending"
    return {**body, "at": revision, "state": state}


def resolve_question(journal, workspace, turn_id, parent, question_id, at, *, command_id=None, answer=None):
    """An answer and expiry compete under the same lock as cancellation."""
    with journal.transaction(write=True) as db:
        target = db.execute(
            "SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category='coding'",
            (turn_id, workspace, parent),
        ).fetchone()
        request = _find_event(db, turn_id, "question.requested", question_id) if target else None
        if request is None or request["seq"] != at:
            raise JournalConflict("Question revision changed. Read the pending question again")
        spec = json.loads(request["body"])
        identity = {field: spec[field] for field in ("question_id", "step", "call_id")}
        payload = {**identity, "at": at, "state": "answered" if command_id else "expired"}
        if command_id:
            validate_answer(spec, answer)
            payload.update(command_id=command_id, answer=answer)
        if saved := _find_event(db, turn_id, "question.resolved", question_id):
            body = json.loads(saved["body"])
            if not command_id or payload == {k: v for k, v in body.items() if k != "resolved_at_ms"}:
                return _receipt(turn_id, question_id, at, body, saved["seq"])
            raise JournalConflict("The question already has a resolution")
        if cancel_target(db, workspace, turn_id)["state"] != "ready":
            raise JournalConflict("The turn is stopping or has ended")
        stamp = max(now_ms(), spec["opened_at_ms"])
        if command_id and stamp >= spec["deadline_ms"]:
            raise JournalConflict("The question deadline passed")
        if not command_id and stamp < spec["deadline_ms"]:
            return None
        payload["resolved_at_ms"] = stamp
        committed = journal.append_in_transaction(
            db, stream=turn_id, workspace=workspace, parent=parent, category="coding", expected_tail=target["tail"],
            command=f"question.resolved/{question_id}", kind="question.resolved", body=payload,
        )
        return _receipt(turn_id, question_id, at, payload, committed)


def protect_question_profile(db):
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS protect_interactive_question_profile BEFORE INSERT ON events
        WHEN NEW.kind IN ('attempt.started','turn.closed')
         AND json_type(NEW.body,'$.interactive_questions') IS NULL
         AND EXISTS (SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                     AND json_type(e.body,'$.interactive_questions')='true')
        BEGIN SELECT RAISE(ABORT,'Recorded questions require a compatible owner'); END
    """)


async def wait_for_question(turn, step, call, spec, prompt):
    key = turn.call_key(step, call["id"])
    if key not in turn.questions:
        request = question_request(turn.id, step, call, spec, now_ms())
        await turn.add("question.requested", key, **request)
    request = turn.questions[key]
    args = (turn.journal, turn.workspace, turn.id, turn.parent, request["question_id"], request["sequence"])

    async def ask_owner():
        answer = await prompt(request)
        if answer is not None:
            with suppress(JournalConflict):
                await asyncio.to_thread(resolve_question, *args, command_id=uuid4().hex, answer=answer)

    task = asyncio.create_task(ask_owner()) if prompt and key not in turn.question_resolutions else None
    try:
        while key not in turn.question_resolutions:
            if now_ms() >= request["deadline_ms"]:
                await asyncio.to_thread(resolve_question, *args)
            rows = await asyncio.to_thread(
                turn.journal.events, turn.workspace, turn.category, turn.id, after=turn.tail, limit=1,
            )
            if rows:
                event = rows[0]
                if event["kind"] != "question.resolved" or event["body"]["question_id"] != request["question_id"]:
                    raise JournalConflict("The pending question boundary changed")
                turn._apply(event["kind"], event["body"], event["seq"])
                turn.tail = event["seq"]
            elif task is not None and not task.done():
                await asyncio.wait({task}, timeout=0.1)
            else:
                if task is not None:
                    task.result()
                    task = None
                await asyncio.sleep(0.1)
    finally:
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    resolution = turn.question_resolutions[key]
    return {k: resolution[k] for k in ("question_id", "state", "answer") if k in resolution}


def describe_question(question):
    token = question["question_id"][:12]
    text = [question["question"], *(f"{option['id']}  {option['label']}"
                                  + (f" · {option['description']}" if option.get("description") else "")
                                  for option in question["choices"])]
    commands = []
    if question["choices"]:
        commands.append(f"/choose {token} CHOICE")
    if question["allow_text"]:
        commands.append(f"/answer {token} TEXT")
    return "\n".join([*text, " · ".join(commands)])


def parse_question_command(question, draft):
    words = draft.split(maxsplit=2)
    if len(words) != 3 or words[0] not in ("/choose", "/answer") or words[1] != question["question_id"][:12]:
        raise ValueError("Use the answer command and ID displayed with the pending question")
    answer = {"choice_id" if words[0] == "/choose" else "text": words[2]}
    validate_answer(question, answer)
    return answer
