"""Native questions and question forms with journaled answers and deadlines."""

import asyncio
import json
import time
from contextlib import suppress
from uuid import UUID, uuid4

from jsonschema import Draft202012Validator

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.turn_cancellation import cancel_target

QUESTION_TOOL_NAME = "ask_user_question"
QUESTION_FORM_TOOL_NAME = "ask_user_questions"
BACKGROUND_QUESTION_TOOL_NAME = "ask_user_in_background"
DEFAULT_TIMEOUT = 300
DEFAULT_ANSWER_WINDOW = 3600
ANSWER_BYTES = 4096
ANSWER_JSON_BYTES = 128 * 1024
QUESTION_FORM_VERSION = 2
BACKGROUND_QUESTION_VERSION = 3


def _host_only(**arguments):
    raise RuntimeError("Questions require a recorded owner with question support")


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
_SINGLE_PROPERTIES = QUESTION_TOOL.parameters["properties"]
QUESTION_FORM_TOOL = ToolDefinition(
    name=QUESTION_FORM_TOOL_NAME,
    description=("Ask the operator a form of two to four related questions that require one complete response. "
                 "Use distinct question IDs. Each answer can be one choice, several choices when multi_select "
                 "is enabled, or text when allowed. Wait for the complete result."),
    parameters={
        "type": "object",
        "properties": {
            "questions": {
                "type": "array", "minItems": 2, "maxItems": 4,
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["id", "question"],
                    "properties": {
                        "id": {"type": "string", "pattern": "^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$"},
                        **{name: _SINGLE_PROPERTIES[name] for name in ("question", "choices", "allow_text")},
                        "multi_select": {"type": "boolean"},
                    },
                },
            },
            "timeout_seconds": _SINGLE_PROPERTIES["timeout_seconds"],
        },
        "required": ["questions"],
        "additionalProperties": False,
    },
    handler=_host_only,
    exclusive=True,
)
_VALIDATE_FORM = Draft202012Validator(QUESTION_FORM_TOOL.parameters)
BACKGROUND_QUESTION_TOOL = ToolDefinition(
    name=BACKGROUND_QUESTION_TOOL_NAME,
    description=("Ask one to four related questions while allowing the current work to continue. "
                 "Set timeout_seconds to zero for immediate background delivery, or wait briefly for an answer. "
                 "A pending result means an accepted late answer will arrive as a separate operator turn."),
    parameters={
        **QUESTION_FORM_TOOL.parameters,
        "properties": {
            "questions": {**QUESTION_FORM_TOOL.parameters["properties"]["questions"], "minItems": 1},
            "timeout_seconds": {"type": "integer", "minimum": 0, "maximum": 3600},
            "answer_window_seconds": {"type": "integer", "minimum": 5, "maximum": 86400},
        },
    },
    handler=_host_only,
    exclusive=True,
)
_VALIDATE_BACKGROUND = Draft202012Validator(BACKGROUND_QUESTION_TOOL.parameters)


def recorded_question_tools(receipts):
    if not receipts.questions_enabled:
        return ()
    tools = (QUESTION_TOOL, QUESTION_FORM_TOOL) if receipts.question_forms else (QUESTION_TOOL,)
    return (*tools, BACKGROUND_QUESTION_TOOL) if receipts.background_questions else tools


def question_event_prefix(tool):
    return {QUESTION_TOOL_NAME: "question", QUESTION_FORM_TOOL_NAME: "question.form",
            BACKGROUND_QUESTION_TOOL_NAME: "question.background"}.get(tool)


def now_ms():
    return time.time_ns() // 1_000_000


def _question_input(arguments):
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
    return {"question": question, "choices": choices, "allow_text": allow_text}


def question_spec(arguments, *, form=False, background=False):
    validator = _VALIDATE_BACKGROUND if background else _VALIDATE_FORM if form else _VALIDATE_QUESTION
    if not validator.is_valid(arguments):
        raise ValueError("Invalid question form schema" if form else "Invalid question schema")
    timeout = {"timeout_seconds": arguments.get("timeout_seconds", 0 if background else DEFAULT_TIMEOUT)}
    if background:
        timeout["answer_window_seconds"] = arguments.get("answer_window_seconds", DEFAULT_ANSWER_WINDOW)
    if not (form or background):
        return {**_question_input(arguments), **timeout}
    items = []
    ids = set()
    for question in arguments["questions"]:
        item_id = question["id"]
        if item_id in ids or "\n" in item_id:
            raise ValueError("Each question in a form requires its own distinct ID")
        items.append({"id": item_id, **_question_input(question), "multi_select": question.get("multi_select", False)})
        if items[-1]["multi_select"] and not items[-1]["choices"]:
            raise ValueError("Multiple selection requires published choices")
        ids.add(item_id)
    return {"questions": items, **timeout}


def question_request(turn_id, step, call, spec, opened_at):
    identity = {"turn_id": turn_id, "step": step, "call_id": call["id"]}
    return {**identity, "question_id": contract_digest(identity), **spec,
            "opened_at_ms": opened_at, "deadline_ms": opened_at + spec["timeout_seconds"] * 1000}


def _validate_item_answer(request, answer):
    if not isinstance(answer, dict):
        raise ValueError("Supply a choice ID or a text answer")
    if set(answer) == {"choice_ids"} and request.get("multi_select"):
        selected = answer["choice_ids"]
        if (
            not isinstance(selected, list) or not 1 <= len(selected) <= len(request["choices"])
            or any(not isinstance(choice_id, str) for choice_id in selected)
            or len(set(selected)) != len(selected)
            or any(choice_id not in {choice["id"] for choice in request["choices"]} for choice_id in selected)
        ):
            raise ValueError("Choose distinct IDs from the published options")
        return
    if set(answer) == {"choice_id"} and not request.get("multi_select"):
        if any(answer["choice_id"] == choice["id"] for choice in request["choices"]):
            return
        raise ValueError("Choice ID is not among the published options")
    if set(answer) == {"text"} and request["allow_text"]:
        text = answer["text"]
        if isinstance(text, str) and text.strip() and "\x00" not in text and len(text.encode()) <= ANSWER_BYTES:
            return
        raise ValueError("Supply a nonblank answer of at most 4096 UTF-8 bytes")
    if request.get("multi_select"):
        raise ValueError("Supply one or more of the published choice IDs")
    raise ValueError("This question requires one of its published choice IDs")


def validate_answer(request, answer):
    if "questions" not in request:
        _validate_item_answer(request, answer)
        return
    if not isinstance(answer, dict) or set(answer) != {"answers"} or not isinstance(answer["answers"], list):
        raise ValueError("Supply a complete answer list for the question form")
    if len(answer["answers"]) != len(request["questions"]):
        raise ValueError("Answer every question before submitting the form")
    for item, entry in zip(request["questions"], answer["answers"], strict=True):
        if not isinstance(entry, dict) or set(entry) != {"id", "answer"} or item["id"] != entry["id"]:
            raise ValueError("Answers must address each published question in order")
        _validate_item_answer(item, entry["answer"])


def question_feedback(request, resolution):
    feedback = {k: resolution[k] for k in ("question_id", "state")}
    if "questions" not in request:
        return {**feedback, **({"answer": resolution["answer"]} if "answer" in resolution else {})}
    if resolution["state"] == "pending":
        return {**feedback, "answer_deadline_ms": resolution["answer_deadline_ms"],
                "questions": [{"id": item["id"], "state": "pending"} for item in request["questions"]]}
    if resolution["state"] == "answered":
        feedback["questions"] = [{**entry, "state": "answered"} for entry in resolution["answer"]["answers"]]
    else:
        feedback["questions"] = [{"id": item["id"], "state": "unanswered"} for item in request["questions"]]
    return feedback


def _receipt(turn_id, question_id, revision, body, sequence):
    return {"turn_id": turn_id, "question_id": question_id, "at": revision, "state": body["state"],
            "sequence": sequence, **({"command_id": body["command_id"]} if "command_id" in body else {})}


def _find_event(db, turn_id, kind, question_id=None):
    return db.execute(
        "SELECT seq,body FROM events WHERE stream=? AND kind=? "
        "AND (? IS NULL OR json_extract(body,'$.question_id')=?) ORDER BY seq DESC LIMIT 1",
        (turn_id, kind, question_id, question_id),
    ).fetchone()


def question_status(db, workspace, turn_id, question_id=None, *, form=False, background=False, darwin=False, headless=False):
    event_prefix = "question.background" if background else "question.form" if form else "question"
    if not turn_id or (request := _find_event(db, turn_id, f"{event_prefix}.requested", question_id)) is None:
        return None
    body = json.loads(request["body"])
    revision, question_id = request["seq"], body["question_id"]
    if resolved := _find_event(db, turn_id, f"{event_prefix}.resolved", question_id):
        return _receipt(turn_id, question_id, revision, json.loads(resolved["body"]), resolved["seq"])
    ready = _question_turn_ready(db, workspace, turn_id, darwin=darwin, headless=headless)
    state = "interrupted" if not ready else "expiring" if now_ms() >= body["deadline_ms"] else "pending"
    return {**body, "at": revision, "state": state}


def resolve_question(
    journal, workspace, turn_id, parent, question_id, at, *, command_id=None, answer=None,
    form=False, background=False, headless=False, darwin=False,
):
    """An answer and expiry compete under the same lock as cancellation."""
    event_prefix = "question.background" if background else "question.form" if form else "question"
    with journal.transaction(write=True) as db:
        category = ("darwin-headless" if headless else "darwin-interactive") if darwin else "coding"
        target = db.execute(
            "SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
            (turn_id, workspace, parent, category),
        ).fetchone()
        if headless:
            scope = _headless_scope(db, workspace, turn_id)
            if background or parent or scope is None or scope["category"] != category:
                raise ValueError("This headless turn has no blocking question support")
        request = _find_event(db, turn_id, f"{event_prefix}.requested", question_id) if target else None
        if request is None or request["seq"] != at:
            raise JournalConflict("Question revision changed. Read the pending question again")
        spec = json.loads(request["body"])
        identity = {field: spec[field] for field in ("question_id", "step", "call_id")}
        payload = {**identity, "at": at, "state": "answered" if command_id else "expired"}
        if command_id:
            if darwin and UUID(command_id).hex != command_id:
                raise ValueError("Supply a canonical answer command ID")
            validate_answer(spec, answer)
            payload.update(command_id=command_id, answer=answer)
        if saved := _find_event(db, turn_id, f"{event_prefix}.resolved", question_id):
            body = json.loads(saved["body"])
            if not command_id or payload == {k: v for k, v in body.items() if k != "resolved_at_ms"}:
                return _receipt(turn_id, question_id, at, body, saved["seq"])
            raise JournalConflict("The question already has a resolution")
        if not _question_turn_ready(db, workspace, turn_id, darwin=darwin, headless=headless):
            raise JournalConflict("The turn is stopping or has ended")
        stamp = max(now_ms(), spec["opened_at_ms"])
        if command_id and stamp >= spec["deadline_ms"]:
            raise JournalConflict("The question deadline passed")
        if not command_id and stamp < spec["deadline_ms"]:
            return None
        if background and not command_id:
            answer_deadline = spec["deadline_ms"] + spec["answer_window_seconds"] * 1000
            if stamp < answer_deadline:
                payload.update(state="pending", answer_deadline_ms=answer_deadline)
        payload["resolved_at_ms"] = stamp
        committed = journal.append_in_transaction(
            db, stream=turn_id, workspace=workspace, parent=parent, category=category, expected_tail=target["tail"],
            command=f"{event_prefix}.resolved/{question_id}", kind=f"{event_prefix}.resolved", body=payload,
        )
        if payload["state"] == "pending":
            from wairu.sessions.background_questions import open_answer_window

            open_answer_window(db, workspace, parent, turn_id, question_id, at, committed, payload["answer_deadline_ms"])
        return _receipt(turn_id, question_id, at, payload, committed)


def _question_turn_ready(db, workspace, turn_id, *, darwin, headless=False):
    if not darwin:
        return cancel_target(db, workspace, turn_id)["state"] == "ready"
    return db.execute("""
        SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND s.category=?
        AND e.kind='darwin.opened' AND json_extract(e.body,'$.darwin_questions.version')=1
        AND NOT EXISTS (SELECT 1 FROM events t WHERE t.stream=s.id
                        AND t.kind IN ('darwin.completed','darwin.abandoned'))
    """, (workspace, turn_id, "darwin-headless" if headless else "darwin-interactive")).fetchone() is not None


def darwin_question_scope(db, workspace, turn_id, *, include_headless=False):
    return db.execute("""
        SELECT s.parent, s.category, coalesce(json_type(e.body,'$.darwin_questions.shared')='true',0) AS shared
        FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND e.kind='darwin.opened'
        AND (s.category='darwin-interactive' OR (? AND s.category='darwin-headless' AND s.parent=''
             AND json_extract(e.body,'$.darwin_questions.version')=1
             AND json_type(e.body,'$.darwin_questions.background') IS NULL))
    """, (workspace, turn_id, include_headless)).fetchone()


def _headless_scope(db, workspace, turn_id):
    return db.execute("""
        SELECT s.category FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.id=? AND s.parent=''
        AND ((s.category='coding' AND e.kind='turn.opened' AND json_type(e.body,'$.headless_questions')='true')
          OR (s.category='darwin-headless' AND e.kind='darwin.opened'
              AND json_extract(e.body,'$.darwin_questions.version')=1
              AND json_type(e.body,'$.darwin_questions.background') IS NULL))
    """, (workspace, turn_id)).fetchone()


def read_headless_question(journal, workspace, turn_id, question_id=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        if (scope := _headless_scope(db, workspace, turn_id)) is None:
            raise ValueError("This headless turn has no blocking question support in this workspace")
        candidates = [
            (row["seq"], form, json.loads(row["body"])) for form, kind in (
                (False, "question.requested"), (True, "question.form.requested"),
            ) if (row := _find_event(db, turn_id, kind, question_id)) is not None
        ]
        if not candidates:
            raise ValueError("No question matches this recorded headless turn")
        _, form, request = max(candidates, key=lambda item: item[0])
        return question_status(db, workspace, turn_id, request["question_id"], form=form,
                               darwin=scope["category"] == "darwin-headless", headless=True)


def read_answer_json(source):
    raw = source.read(ANSWER_JSON_BYTES + 1)
    if len(raw) > ANSWER_JSON_BYTES:
        raise ValueError("Question answer JSON exceeds 128 KiB")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Supply valid question answer JSON") from exc


def answer_headless_question(journal, workspace, turn_id, question_id, at, command_id, answer):
    if type(at) is not int or at < 1 or not command_id:
        raise ValueError("Supply the question revision and an answer command ID")
    with journal.transaction() as db:
        db.execute("BEGIN")
        if (scope := _headless_scope(db, workspace, turn_id)) is None:
            raise ValueError("This headless turn has no blocking question support in this workspace")
        form = _find_event(db, turn_id, "question.form.requested", question_id) is not None
    return resolve_question(journal, workspace, turn_id, "", question_id, at, command_id=command_id,
                            answer=answer, form=form, headless=True, darwin=scope["category"] == "darwin-headless")


def protect_question_profile(db, *, version=None):
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS protect_interactive_question_profile BEFORE INSERT ON events
        WHEN NEW.kind IN ('attempt.started','turn.closed')
         AND json_type(NEW.body,'$.interactive_questions') IS NULL
         AND EXISTS (SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                     AND json_type(e.body,'$.interactive_questions')='true')
        BEGIN SELECT RAISE(ABORT,'Recorded questions require a compatible owner'); END
    """)
    if version == QUESTION_FORM_VERSION:
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS protect_question_form_profile BEFORE INSERT ON events
            WHEN NEW.kind IN ('attempt.started','turn.closed')
             AND coalesce(json_extract(NEW.body,'$.question_version'),0) != 2
             AND EXISTS (SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.seq=1
                         AND json_extract(e.body,'$.question_version')=2)
            BEGIN SELECT RAISE(ABORT,'Recorded question forms require a compatible owner'); END
        """)
    if version == BACKGROUND_QUESTION_VERSION:
        from wairu.sessions.background_questions import install_background_questions

        install_background_questions(db)


async def wait_for_question(turn, step, call, spec, prompt):
    event_prefix = question_event_prefix(call["name"])
    if event_prefix is None:
        raise ValueError("Unknown native question tool")
    form = event_prefix == "question.form"
    background = event_prefix == "question.background"
    headless = turn.opened.get("headless_questions") is True
    key = turn.call_key(step, call["id"])
    if key not in turn.questions:
        request = question_request(turn.id, step, call, spec, now_ms())
        await turn.add(f"{event_prefix}.requested", key, **request)
    request = turn.questions[key]
    args = (turn.journal, turn.workspace, turn.id, turn.parent, request["question_id"], request["sequence"])

    async def ask_owner():
        answer = await prompt(request)
        if answer is not None:
            with suppress(JournalConflict):
                await asyncio.to_thread(resolve_question, *args, command_id=uuid4().hex, answer=answer,
                                        form=form, background=background)

    task = (asyncio.create_task(ask_owner())
            if prompt and key not in turn.question_resolutions and now_ms() < request["deadline_ms"] else None)
    try:
        while key not in turn.question_resolutions:
            if headless:
                from wairu.sessions.turn_pausing import require_effect_continuation

                await asyncio.to_thread(require_effect_continuation, turn)
            if now_ms() >= request["deadline_ms"]:
                await asyncio.to_thread(resolve_question, *args, form=form, background=background, headless=headless)
            rows = await asyncio.to_thread(
                turn.journal.events, turn.workspace, turn.category, turn.id, after=turn.tail, limit=1,
            )
            if rows:
                event = rows[0]
                if event["kind"] != f"{event_prefix}.resolved" or event["body"]["question_id"] != request["question_id"]:
                    raise JournalConflict("The pending question boundary changed")
                turn._apply(event["kind"], event["body"], event["seq"])
                turn.tail = event["seq"]
                if headless and turn._on_receipt is not None:
                    turn._on_receipt(turn.id, event["kind"], event["body"], event["seq"])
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
    return question_feedback(request, turn.question_resolutions[key])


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


FORM_COMMANDS = frozenset({"/next", "/back", "/choose", "/answer", "/submit"})


class QuestionFormDraft:
    """Keep uncommitted answers keyed by the published item IDs."""

    def __init__(self, request):
        self.request = request
        self.items = request["questions"]
        self.token = request["question_id"][:12]
        self.index = 0
        self.answers = {}

    def apply(self, draft, *, writable=True):
        words = draft.split(maxsplit=3)
        if len(words) < 2 or words[0] not in FORM_COMMANDS or words[1] != self.token:
            raise ValueError("Use a command and form ID shown with the active question")
        command, *args = words
        if command in ("/next", "/back") and len(args) == 1:
            target = self.index + (1 if command == "/next" else -1)
            if not 0 <= target < len(self.items):
                raise ValueError("Already at the end of the form in that direction")
            self.index = target
            return None
        if not writable:
            raise ValueError("This shared host is read-only")
        if command == "/submit" and len(args) == 1:
            answer = {"answers": [{"id": item["id"], "answer": self.answers[item["id"]]}
                                  for item in self.items if item["id"] in self.answers]}
            validate_answer(self.request, answer)
            return answer
        item = self.items[self.index]
        if command not in ("/choose", "/answer") or len(args) != 3 or args[1] != item["id"]:
            raise ValueError("Include the displayed form ID and current question ID")
        text = args[2]
        if command == "/answer":
            answer = {"text": text}
        elif item["multi_select"]:
            answer = {"choice_ids": text.split()}
        else:
            answer = {"choice_id": text.strip()}
        _validate_item_answer(item, answer)
        self.answers[item["id"]] = answer
        return None

    def describe(self, *, writable=True):
        item = self.items[self.index]
        identity = f"{self.token} {item['id']}"
        answer = self.answers.get(item["id"], {})
        selected = answer.get("choice_ids", [answer.get("choice_id")])
        lines = [f"Question {self.index + 1} of {len(self.items)} · {len(self.answers)} answered", item["question"]]
        for option in item["choices"]:
            flag = "[x]" if option["id"] in selected else "[ ]"
            description = f" · {option['description']}" if option.get("description") else ""
            lines.append(f"{flag} {option['id']}  {option['label']}{description}")
        if "text" in answer:
            lines.append(f"Draft text: {json.dumps(answer['text'], ensure_ascii=False)}")
        if writable and item["choices"]:
            choices = "CHOICE [CHOICE ...]" if item["multi_select"] else "CHOICE"
            lines.append(f"/choose {identity} {choices}")
        if writable and item["allow_text"]:
            lines.append(f"/answer {identity} TEXT")
        navigation = []
        if self.index:
            navigation.append(f"/back {self.token}")
        if self.index + 1 < len(self.items):
            navigation.append(f"/next {self.token}")
        if writable:
            navigation.append(f"/submit {self.token}")
        lines.append(" · ".join(navigation))
        return "\n".join(lines)
