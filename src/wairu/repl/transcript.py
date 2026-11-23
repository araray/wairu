"""User-visible conversation rows over the persisted model history."""

import hashlib
from collections.abc import Iterable
from typing import Any

from wairu.sessions.background_questions import background_answer_text
from wairu.sessions.journal import contract_bytes


def _role(message) -> str:
    role = getattr(message, "role", "")
    return str(getattr(role, "value", role) or "")


def _row(role: str, content: str, timestamp) -> dict:
    return {"role": role, "content": content,
            "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else timestamp}


def steering_row(message: dict, turn_id: str) -> dict:
    return {**_row("user", message["text"], message["timestamp"]),
            "kind": "steering", "turn_id": turn_id, "command_id": message["command_id"]}


def count_prompts(rows) -> int:
    return sum(row["role"] == "user" and row.get("kind") != "steering" for row in rows)


def _visible_messages(messages: Iterable, continuations: set[str]):
    # Recognize a complete native tool group, including imported or forked
    # histories whose original operator receipts are not in this workspace.
    pending: set[str] = set()
    completed = False
    for message in messages:
        role = _role(message)
        content = str(getattr(message, "content", "") or "")
        calls = getattr(message, "tool_calls", None) or ()
        if role == "tool":
            call_id = getattr(message, "tool_call_id", None)
            completed = call_id in pending
            if completed:
                pending.remove(call_id)
            else:
                pending.clear()
            continue
        tool_continuation = role == "user" and completed and not pending and content.strip() in continuations
        completed = False
        pending = {call["id"] for call in calls if call.get("id")} if role == "assistant" else set()
        if len(pending) != len(calls):
            pending.clear()
        inline_media = role == "user" and not content and bool((getattr(message, "metadata", None) or {}).get("inline_images"))
        if (role in {"user", "assistant"} and not tool_continuation and not inline_media
                and not (role == "assistant" and calls and not content.strip())):
            yield _row(role, content, getattr(message, "timestamp", None))


def _prefix_digests(messages: list, ends: set[int]) -> dict[int, str]:
    """Compute the token-independent history receipts at all selected stops in one pass."""
    if not ends:
        return {}
    prefix = hashlib.sha256(b'{"messages":[')
    digests = {}
    for count in range(1, max(ends) + 1):
        if count > 1:
            prefix.update(b",")
        prefix.update(contract_bytes(messages[count - 1].model_dump(mode="json", exclude={"tokens"})))
        if count in ends:
            end = prefix.copy()
            end.update(b"]}")
            digests[count] = end.hexdigest()
    return digests


def project_transcript(messages: list, ranges: Iterable[dict], *, storage: str | None,
                       continuations: set[str]) -> list[dict[str, Any]]:
    """Use journal prompts/replies only at their corresponding saved native positions."""
    candidates = []
    for turn in ranges:
        start, end = turn["start"], turn["end"]
        if (
            storage is None or turn["storage"] != storage or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(messages)
            or not isinstance(turn["prompt"], str) or not isinstance(turn["response"], str)
        ):
            continue
        answer = messages[end - 1]
        if (
            _role(answer) != "assistant" or getattr(answer, "id", None) != turn["assistant_id"]
            or getattr(answer, "tool_calls", None) or getattr(answer, "content", None) != turn["native_answer"]
        ):
            continue
        candidates.append(turn)
    digests = _prefix_digests(messages, {turn["end"] for turn in candidates})
    rows = []
    previous = 0
    for turn in candidates:
        start, end = turn["start"], turn["end"]
        if start < previous or digests[end] != turn["digest"]:
            continue
        rows.extend(_visible_messages(messages[previous:start], continuations))
        prompt = background_answer_text(turn["prompt"]) if turn["background"] else turn["prompt"]
        rows.append(_row("user", prompt, turn["asked_at"]))
        rows.extend(steering_row(message, turn["turn_id"]) for message in turn.get("steering", ()))
        if turn["response"]:
            rows.append(_row("assistant", turn["response"], turn["answered_at"]))
        previous = end
    rows.extend(_visible_messages(messages[previous:], continuations))
    return rows
