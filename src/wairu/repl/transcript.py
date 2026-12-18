"""User-visible conversation rows over the persisted model history."""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from wairu.sessions.background_questions import background_answer_text
from wairu.sessions.journal import contract_bytes
from wairu.sessions.required_check import required_check_failed
from wairu.spec_verification import spec_completion_failed
from wairu.sessions.response_schema import response_failure_text
from wairu.sessions.tool_outcomes import TOOL_STOP_DIAGNOSTICS


def _role(message) -> str:
    role = getattr(message, "role", "")
    return str(getattr(role, "value", role) or "")


def _row(role: str, content: str, timestamp) -> dict:
    return {"role": role, "content": content,
            "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else timestamp}


def steering_row(message: dict, turn_id: str) -> dict:
    return {**_row("user", message["text"], message["timestamp"]),
            "kind": "steering", "turn_id": turn_id, "command_id": message["command_id"]}


def tool_text_row(message: dict, turn_id: str) -> dict:
    return {**_row("assistant", message["text"], message["at"]),
            "kind": "tool_text", "turn_id": turn_id, "sequence": message["seq"]}


def count_prompts(rows) -> int:
    return sum(row["role"] == "user" and row.get("kind") != "steering" for row in rows)


def recorded_darwin_rows(turns: Iterable[dict]) -> Iterable[dict]:
    for turn in turns:
        background = turn.get("background_reply")
        yield {**_row("user", turn["prompt"], turn["asked_at"]), "turn_id": turn["turn_id"],
               **({"kind": "background_answer"} if background else {})}
        reply = {**_row("assistant", turn["response"], turn["answered_at"]), "turn_id": turn["turn_id"]}
        if turn.get("outcome") == "invalid_response":
            reply["kind"] = "diagnostic"
        if status := turn.get("verification"):
            reply["required_check"] = {"status": status}
            if status != "passed":
                reply["kind"] = "diagnostic"
        yield reply


def recorded_turn_rows(turn: dict) -> Iterable[dict]:
    prompt = background_answer_text(turn["prompt"]) if turn["background"] else turn["prompt"]
    row = _row("user", prompt, turn["asked_at"])
    if turn["background"]:
        row["kind"] = "background_answer"
    yield row
    for message in turn.get("tool_texts", ()):
        yield tool_text_row(message, turn["turn_id"])
    for message in turn.get("steering", ()):
        yield steering_row(message, turn["turn_id"])
    response = turn["response"]
    if reason := turn.get("response_validation_reason"):
        response = response_failure_text(reason)
    check = turn.get("required_check")
    spec = turn.get("spec_verification")
    if response or check:
        row = _row("assistant", response, turn["answered_at"])
        if (reason or turn.get("tool_stop") in TOOL_STOP_DIAGNOSTICS
                or turn.get("output_truncated") or required_check_failed(check) or spec_completion_failed(spec)):
            row["kind"] = "diagnostic"
        if type(limit := turn.get("tool_round_limit_reached")) is int and limit > 0:
            row["tool_round_limit_reached"] = limit
        if turn.get("output_truncated"):
            row["output_truncated"] = True
        if turn.get("truncated_tool_stream"):
            row["truncated_tool_stream"] = True
        if check:
            row["required_check"] = check
        if spec:
            row["spec_verification"] = spec
        yield row


async def copy_last_reply(rows: list[dict], *, suspend=None) -> str:
    from wairu.tui.clipboard import copy_text

    for row in reversed(rows):
        text = row.get("content")
        if (row.get("role") == "assistant" and row.get("kind") not in {"tool_text", "diagnostic"}
                and isinstance(text, str) and text.strip()):
            if await copy_text(text, suspend=suspend) == "desktop":
                return f"Copied reply to clipboard · {len(text):,} characters"
            return f"Sent reply to terminal clipboard · {len(text):,} characters · unverified"
    raise ValueError("No completed assistant reply to copy.")


def export_markdown(rows: list[dict], path: Path) -> int:
    """Write only the user-visible conversation to a new owner-only file."""
    from wairu.plugins.workspace import write_new_private_file

    parts = ["# Wairu conversation"]
    for row in rows:
        role, text = row.get("role"), row.get("content")
        if role in {"user", "assistant"} and isinstance(text, str) and text:
            label = "User steering" if row.get("kind") == "steering" else role.capitalize()
            parts.append(f"## {label}\n\n{text}")
    if len(parts) == 1:
        raise ValueError("There are no conversation messages to export.")
    write_new_private_file(path, ("\n\n".join(parts) + "\n").encode("utf-8"))
    return len(parts) - 1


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
            row = _row(role, content, getattr(message, "timestamp", None))
            if role == "assistant" and calls:
                row["kind"] = "tool_text"
            yield row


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


def imported_history_rows(rows):
    """Project transferred native messages into the same visible text as the REPL."""
    from llmcore.models import Message

    from wairu.integrations.grimoire_runtime import bundled_runtime

    continuation = bundled_runtime().render("wairu/turn/continuation_direct_answer").strip()
    return project_transcript([Message(**row) for row in rows], (), storage=None, continuations={continuation})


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
        rows.extend(recorded_turn_rows(turn))
        previous = end
    rows.extend(_visible_messages(messages[previous:], continuations))
    return rows
