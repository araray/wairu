"""Reopen text already sent from a trusted reader in the current recorded turn."""

import asyncio
import json
import re
from base64 import b64encode
from hashlib import sha256
from pathlib import PurePosixPath

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT

SAVED_TEXT_READ_TOOL = "read_saved_text"
SAVED_TEXT_READ_POLICY = 3
SAVED_NUMBERED_READ_POLICY = 4
MAX_SAVED_TEXT_READS = 32
_DIGEST = re.compile(r"[a-f0-9]{64}")


def saved_text_reads_enabled(policy):
    return (policy or {}).get("rolling_read_evidence") in (SAVED_TEXT_READ_POLICY, SAVED_NUMBERED_READ_POLICY)


def saved_numbered_reads_enabled(policy):
    return (policy or {}).get("rolling_read_evidence") == SAVED_NUMBERED_READ_POLICY


def valid_saved_text_source(source):
    if not isinstance(source, str) or not source or "\0" in source:
        return False
    path = PurePosixPath(source)
    return bool(path.parts and not path.is_absolute() and ".." not in path.parts and path.as_posix() == source)


def _selector(turn, message_id, sequence):
    return contract_digest({"turn": turn.id, "message": message_id, "receipt": sequence, "kind": "saved_text"})[:32]


def _verified_result(turn, step, call_id):
    key = turn.call_key(step, call_id)
    saved = turn.results.get(key, {})
    execution = saved.get("result", {})
    name = execution.get("tool_name")
    whole = name == "read_file" and execution.get("local_text_read") is True
    numbered = (name == "read_file_lines" and execution.get("file_page") is True
                and saved_numbered_reads_enabled(turn.coding_rolling_policy))
    if (saved.get("executed") is True and (whole or numbered)
            and valid_saved_text_source(execution.get("local_text_source"))):
        return execution
    return None


def covered_tool_results(turn, covered, *tool_names):
    """Link native feedback to the exact assistant occurrence and call arguments."""
    from llmcore.context.tool_feedback import response_tool_calls

    by_assistant = {body["request_id"]: (step, body) for step, body in turn.steps.items() if body.get("request_id")}
    active = {}
    for message in covered:
        if message.role == "assistant":
            active = {}
            if message.id not in by_assistant:
                continue
            step, proposal = by_assistant[message.id]
            declared = response_tool_calls({"message": {
                "tool_calls": message.tool_calls or message.metadata.get("tool_calls"),
            }}) or []
            calls = {call["id"]: call for call in declared}
            for call in proposal["calls"]:
                call_id = call["id"]
                function = calls.get(call_id, {}).get("function", {})
                name = call["name"]
                if name in tool_names and function.get("name") == name and json.loads(function["arguments"]) == call["arguments"]:
                    active[call_id] = (message.id, step, call)
        elif message.role == "tool":
            call_id = message.tool_call_id or message.metadata.get("tool_call_id")
            if entry := active.pop(call_id, None):
                yield message, *entry
        else:
            active = {}


def _saved_feedback(execution):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    # Recorded native feedback uses journal key order, even in the live worker.
    return format_tool_result_content(json.loads(contract_bytes(execution)))


def match_saved_text_reads(turn, covered):
    """Bind covered native result messages to the original assistant and host receipt."""
    matched = {}
    for message, assistant, step, call in covered_tool_results(turn, covered, "read_file", "read_file_lines"):
        call_id = call["id"]
        execution = _verified_result(turn, step, call_id)
        if execution and message.content == _saved_feedback(execution):
            sequence = turn.result_sequences[turn.call_key(step, call_id)]
            matched[message.id] = {
                "ref": _selector(turn, message.id, sequence), "source": message.id,
                "assistant": assistant, "step": step, "call_id": call_id, "receipt": sequence,
                "sha256": sha256(message.content.encode()).hexdigest(),
            }
    return matched


def valid_saved_text_roster(turn, cut):
    roster = cut.get("saved_text_reads")
    if not isinstance(roster, list) or len(roster) > MAX_SAVED_TEXT_READS:
        return False
    try:
        quotes = [json.loads(line) for line in cut["text"].split("\n") if line.startswith("{")]
    except (ValueError, RecursionError):
        return False
    rendered = [(quote.get("source"), quote["saved_text"]) for quote in quotes
                if isinstance(quote, dict) and "saved_text" in quote]
    fields = {"ref", "source", "assistant", "step", "call_id", "receipt", "sha256"}
    positions = {source: index for index, source in enumerate(cut["source_ids"])}
    seen, last = set(), -1
    for entry in roster:
        if (not isinstance(entry, dict) or entry.keys() != fields
                or not all(isinstance(entry[field], str) for field in ("ref", "source", "assistant", "call_id", "sha256"))
                or not _DIGEST.fullmatch(entry["sha256"])):
            return False
        source, assistant = positions.get(entry["source"]), positions.get(entry["assistant"])
        step, call_id, sequence = entry["step"], entry["call_id"], entry["receipt"]
        if (source is None or assistant is None or assistant >= source or source <= last
                or type(step) is not int or not 0 <= step < cut["step"] - 1
                or type(sequence) is not int or sequence in seen
                or turn.steps.get(step, {}).get("request_id") != entry["assistant"]
                or turn.result_sequences.get(turn.call_key(step, call_id)) != sequence
                or not _verified_result(turn, step, call_id)
                or _selector(turn, entry["source"], sequence) != entry["ref"]):
            return False
        seen.add(sequence)
        last = source
    return rendered == [(entry["source"], entry["ref"]) for entry in roster]


def saved_text_page(text, offset, limit):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
        raise ValueError("Invalid saved text page offset or size")
    if offset > len(text):
        raise ValueError("Saved text page offset exceeds the available range")
    data = text[offset:offset + limit]
    try:
        content, encoding = data.decode(), "utf-8"
    except UnicodeDecodeError:
        content, encoding = b64encode(data).decode("ascii"), "base64"
    end = offset + len(data)
    return {"encoding": encoding, "data": content,
            "start": offset, "end": end, "next_offset": end if end < len(text) else None,
            "available_bytes": len(text)}


def _text_page(execution, entry, offset, limit):
    text = _saved_feedback(execution).encode()
    if sha256(text).hexdigest() != entry["sha256"]:
        raise ValueError("Saved text differs from its recorded feedback")
    return {"ref": entry["ref"], "scope": f"historical {execution['tool_name']} feedback",
            **saved_text_page(text, offset, limit)}


def observe_saved_text_page(turn, body, sequence):
    """Derive a content-free link from the range admitted by the active cut."""
    execution = body["result"]
    if (execution.get("tool_name") != SAVED_TEXT_READ_TOOL or execution.get("success") is not True
            or body.get("executed") is not True or body.get("pending") is not None):
        return None
    step, call_id = body.get("step"), execution.get("call_id")
    cut = turn.rolling_cut or {}
    attempt = turn.provider_attempt or {}
    if "sequence" not in cut or _projected_cut(attempt) != cut["sequence"] or attempt.get("step") != step:
        return None
    arguments = next((call["arguments"] for call in turn.steps.get(step, {}).get("calls", ())
                      if call["name"] == SAVED_TEXT_READ_TOOL and call["id"] == call_id), {})
    entry = next((item for item in cut.get("saved_text_reads", ()) if item["ref"] == arguments.get("ref")), None)
    source = _verified_result(turn, entry["step"], entry["call_id"]) if entry else None
    if source is None:
        return None
    try:
        page = _text_page(source, entry, arguments.get("offset", 0), arguments.get("limit", 1024))
    except ValueError:
        return None
    if execution.get("result") != page:
        return None
    return {"context_cut_sequence": cut["sequence"], "source_result_sequence": entry["receipt"],
            "result_sequence": sequence, "start": page["start"], "end": page["end"],
            "available_bytes": page["available_bytes"]}


def _projected_cut(attempt):
    return attempt.get("rolling_cut_sequence", attempt.get("pressure_sequence"))


class SavedTextReader:
    def __init__(self, turn, allowed):
        self.turn = turn
        self.allowed = allowed

    def definition(self):
        source = "read_file or read_file_lines" if saved_numbered_reads_enabled(self.turn.coding_rolling_policy) else "read_file"
        return ToolDefinition(
            name=SAVED_TEXT_READ_TOOL,
            description=f"Reopen bytes of historical {source} feedback using a saved_text selector from this turn's handoff.",
            parameters={"type": "object", "properties": {
                "ref": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": 1024},
            }, "required": ["ref"], "additionalProperties": False},
            handler=self.read, idempotent=True,
        )

    async def read(self, ref: str, offset: int = 0, limit: int = 1024):
        cut = self.turn.rolling_cut or {}
        entry = next((item for item in cut.get("saved_text_reads", ()) if item["ref"] == ref), None)
        execution = _verified_result(self.turn, entry["step"], entry["call_id"]) if entry else None
        if execution is None or not self.allowed(execution["tool_name"], None):
            raise ValueError("Saved text selector is unavailable")
        # The cut is projected on the wire only after the next request starts.
        if _projected_cut(self.turn.provider_attempt or {}) != cut["sequence"]:
            raise ValueError("Saved text selector is unavailable")
        name, source = execution["tool_name"], execution["local_text_source"]
        if not await asyncio.to_thread(self.allowed, name, source):
            raise ValueError("Saved text access was withdrawn")
        page = _text_page(execution, entry, offset, limit)
        if not await asyncio.to_thread(self.allowed, name, source) or self.turn.rolling_cut is not cut:
            raise ValueError("Saved text access was withdrawn")
        return page
