"""Project recorded Wairu questions onto ACP form and text inputs."""

import json
import re

from acp.schema import ElicitationSchema

from wairu.sessions.journal import contract_digest
from wairu.sessions.user_questions import ANSWER_BYTES, validate_answer

BACKGROUND_ADDRESS = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_.-]{0,127})/([a-f0-9]{64})@([1-9][0-9]{0,17})")
_BACKGROUND_PAGE = re.compile(r"([a-f0-9]{12})\.([1-9][0-9]{0,18})\.([1-9][0-9]{0,18})")


def background_address(question):
    return f"{question['turn_id']}/{question['question_id']}@{question['at']}"


def background_page_token(scope, after, through):
    return f"{contract_digest(scope)[:12]}.{after}.{through}"


def background_page_cursors(scope, token):
    match = _BACKGROUND_PAGE.fullmatch(token)
    if not match:
        raise ValueError("Use the page cursor displayed with the question list")
    fingerprint, after, through = match.groups()
    if fingerprint != contract_digest(scope)[:12]:
        raise ValueError("The question page belongs to a different conversation or turn scope")
    return int(after), int(through)


def question_address(question):
    address = {
        "turnId": question["turn_id"], "questionId": question["question_id"],
        "at": question["at"] if "at" in question else question["sequence"],
        "deadlineMs": question["deadline_ms"],
    }
    if "stage" in question:
        address["stage"] = question["stage"]
    if "answer_deadline_ms" in question:
        address["answerDeadlineMs"] = question["answer_deadline_ms"]
    return address


def elicitation_schema(question):
    properties, required = {}, []
    grouped = "questions" in question
    for number, item in enumerate(question.get("questions", [question]), 1):
        key = f"q{number}"
        choices, allow_text = item["choices"], item["allow_text"]
        title = item["question"] if grouped else "Response"
        if choices:
            options = [{"const": choice["id"], "title": choice["label"],
                        **({"description": choice["description"]} if choice.get("description") else {})}
                       for choice in choices]
            select = ({"type": "array", "items": {"anyOf": options},
                       "minItems": 1, "maxItems": len(options)}
                      if item.get("multi_select") else {"type": "string", "oneOf": options})
            properties[key] = {**select, "title": title}
            if not allow_text:
                required.append(key)
        if allow_text:
            text_key = f"{key}_text"
            properties[text_key] = {"type": "string", "minLength": 1, "maxLength": ANSWER_BYTES,
                                    "title": f"{title} (write-in)" if choices else title}
            if not choices:
                required.append(text_key)
    return ElicitationSchema.model_validate({"type": "object", "properties": properties, "required": required})


def elicitation_answer(question, content):
    remaining = dict(content or {})
    items = question.get("questions", [question])
    answers = []
    for number, item in enumerate(items, 1):
        key = f"q{number}"
        choice = remaining.pop(key, None)
        text = remaining.pop(f"{key}_text", None)
        if (choice is None) == (text is None):
            raise ValueError("Supply one answer per question")
        field = "choice_ids" if item.get("multi_select") else "choice_id"
        answer = {"text": text} if text is not None else {field: choice}
        answers.append({"id": item.get("id"), "answer": answer})
    if remaining:
        raise ValueError("The form included an unknown field")
    result = {"answers": answers} if "questions" in question else answers[0]["answer"]
    validate_answer(question, result)
    # Checkbox clients can send a set in any order. Use the displayed order
    # after validating the original list, including duplicates.
    for item, entry in zip(items, answers, strict=True):
        if selected := entry["answer"].get("choice_ids"):
            entry["answer"]["choice_ids"] = [choice["id"] for choice in item["choices"] if choice["id"] in selected]
    return result


def question_notice(question, *, can_resume_form=False):
    lines = ["Wairu is waiting for an answer to the recorded question."]
    answers = []
    for item in question.get("questions", [question]):
        label = f"{item['id']} · " if "id" in item else ""
        lines.extend(("", label + item["question"]))
        for choice in item["choices"]:
            detail = f" · {choice['description']}" if choice.get("description") else ""
            lines.append(f"- {choice['id']} · {choice['label']}{detail}")
        if item["allow_text"]:
            lines.append("- Free text is accepted.")
        if item.get("multi_select"):
            example = {"choice_ids": ["CHOICE_ID"]}
        elif item["choices"]:
            example = {"choice_id": "CHOICE_ID"}
        else:
            example = {"text": "YOUR_ANSWER"}
        answers.append({"id": item.get("id"), "answer": example})
    example = {"answers": answers} if "questions" in question else answers[0]["answer"]
    background = "stage" in question
    token = background_address(question) if background else question["question_id"][:12]
    if background:
        lines[0] = "Wairu has a recorded background question."
        lines.extend(("", "If the answer window changes, send `questions` to get the current address."))
    if can_resume_form:
        lines.extend(("", "Send `resume` to reopen the editor form."))
    lines.extend(("", "Replace the placeholders and send this text to answer.",
                  "", "```text", f"answer {token} {json.dumps(example)}", "```"))
    if not background:
        lines.extend(("", f"Send `cancel {token}` to stop the recorded turn."))
    return "\n".join(lines)
