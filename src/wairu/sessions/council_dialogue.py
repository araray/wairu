"""Give individually selected conversation evidence to private Council seats."""

from __future__ import annotations

import re
from uuid import UUID

from wairu.sessions.darwin_dialogue import (
    dialogue_source_text,
    read_dialogue,
    select_dialogue_lines,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_commands import approval_evidence_allowed

DIALOGUE_SCHEMA = "wairu.council.dialogue-passages.v1"
CONVERSATION_FILE_SCHEMA = "wairu.council.conversation-passages.v2"
CONVERSATION_SCHEMAS = frozenset({DIALOGUE_SCHEMA, CONVERSATION_FILE_SCHEMA})
CONVERSATION_ORIGINS = frozenset({"dialogue", "conversation_file"})
DIALOGUE_BASE_SHA256 = "dialogue_base_sha256"
_SELECTOR = re.compile(r"([\w.-]+)=([0-9a-fA-F-]{32,36})@([1-9][0-9]{0,17})(?::([^:]+))?")
_FILE_SELECTOR = re.compile(
    r"([\w.-]+)=([0-9a-fA-F-]{32,36})#([1-9][0-9]{0,17})(?:\.([1-9][0-9]{0,8}))?:([1-9][0-9]{0,8})-([1-9][0-9]{0,8})"
)
_RANGE_FIELDS = ("first_exchange_line", "last_exchange_line")


def dialogue_reference(entry: dict, *, excerpt_line: int | None = None) -> dict:
    proof = entry["dialogue"]
    reference = {key: proof[key] for key in ("turn_id", "closing_sequence", "engine", *_RANGE_FIELDS) if key in proof}
    if excerpt_line is not None and "first_exchange_line" in proof:
        reference["exchange_line"] = proof["first_exchange_line"] + excerpt_line - 1
    return reference


def conversation_file_reference(entry: dict, *, excerpt_line: int | None = None) -> dict:
    reference = {key: value for key, value in entry["file_read"].items() if key != "conversation_sha256"}
    reference["byte_scope"] = "archived_passage"
    if excerpt_line is not None:
        reference["file_line"] = reference["first_line"] + excerpt_line - 1
    return reference


def _dialogue_entry(text: str, proof: dict) -> dict:
    from wairu.sessions.council_sources import _file_entry, passage_type

    source = f"dialogue:{proof['turn_id']}@{proof['closing_sequence']}"
    if "first_exchange_line" in proof:
        source += f":{proof['first_exchange_line']}-{proof['last_exchange_line']}"
    revision = "sha256:" + contract_digest({"dialogue": proof, "text": text})
    span = passage_type()(source, revision, 0, len(text.encode("utf-8")), text)
    return {**_file_entry(span), "origin": "dialogue", "dialogue": proof}


def _file_read_entry(text: str, proof: dict) -> dict:
    from wairu.sessions.council_sources import _file_entry, passage_type

    span = passage_type()(proof["path"], proof["revision"], 0, len(text.encode("utf-8")), text)
    return {**_file_entry(span), "entry_id": contract_digest({"passage": span.entry_id, "file_read": proof}),
            "first_line": proof["first_line"], "last_line": proof["last_line"],
            "origin": "conversation_file", "file_read": proof}


def freeze_dialogue_sources(journal, workspace: str, conversation: str, specs: list[str], seats: list[str],
                            max_bytes: int, *, client=None, file_specs=(), allow_file_read=None) -> dict:
    from wairu.sessions.council_sources import _packet

    entries, grants, saved = {}, {seat: [] for seat in seats}, {}
    for spec in specs:
        match = _SELECTOR.fullmatch(spec)
        if not match:
            raise ValueError("Use --cite-dialogue SEAT=TURN@CLOSING_SEQUENCE[:FIRST-LAST].")
        seat, turn, closing, line_range = match.groups()
        if seat not in grants:
            raise ValueError(f"Dialogue grant names unknown Council seat {seat}.")
        try:
            turn = UUID(turn).hex
        except ValueError as exc:
            raise ValueError("Use the full recorded dialogue turn ID.") from exc
        sequence = int(closing)
        if turn not in saved:
            matches = read_dialogue(journal, workspace, conversation, limit=1, only_turn=turn, all_native_sessions=True)
            if not matches:
                raise ValueError("Select a settled exchange from this conversation and workspace.")
            exchange = matches[0]
            text = dialogue_source_text(exchange)
            if not approval_evidence_allowed(client, text):
                raise ValueError("A selected exchange contains a recognized credential.")
            saved[turn] = (exchange, text)
        exchange, text = saved[turn]
        if exchange["sequence"] != sequence:
            raise ValueError("The selected dialogue closing sequence differs from the saved exchange.")
        proof = {"turn_id": turn, "closing_sequence": sequence, "engine": exchange["engine"],
                 "conversation_sha256": contract_digest({"conversation": conversation})}
        if line_range is not None:
            first, last, text = select_dialogue_lines(text, line_range)
            if not text.strip():
                raise ValueError("Select dialogue lines with visible text for the Council.")
            proof.update(first_exchange_line=first, last_exchange_line=last)
        if len(text.encode("utf-8")) > max_bytes:
            raise ValueError("The selected dialogue exceeds the configured Council source byte allowance.")
        entry = _dialogue_entry(text, proof)
        key = entry["entry_id"]
        if key in grants[seat]:
            raise ValueError("Grant an exchange only once per Council seat.")
        entries[key] = entry
        grants[seat].append(key)

    if file_specs:
        from wairu.sessions.dialogue_file_reads import read_conversation_file_range

        scope = contract_digest({"conversation": conversation})
        for spec in file_specs:
            match = _FILE_SELECTOR.fullmatch(spec)
            if match is None:
                raise ValueError("Use --cite-file-read SEAT=TURN#RECEIPT[.BATCH]:FIRST-LAST.")
            seat, turn, receipt, batch, first, last = match.groups()
            if seat not in grants:
                raise ValueError(f"File read grant names unknown Council seat {seat}.")
            text, proof = read_conversation_file_range(
                journal, workspace, conversation, turn, int(receipt), int(batch) if batch else None,
                int(first), int(last), client=client, allowed=allow_file_read, max_bytes=max_bytes,
            )
            entry = _file_read_entry(text, {**proof, "conversation_sha256": scope})
            key = entry["entry_id"]
            if key in grants[seat]:
                raise ValueError("Grant a file read range only once per Council seat.")
            entries[key] = entry
            grants[seat].append(key)
    return _packet(None, list(entries), entries, grants, schema=CONVERSATION_FILE_SCHEMA if file_specs else DIALOGUE_SCHEMA)


def combine_dialogue_sources(base: dict, dialogue: dict) -> dict:
    from wairu.sessions.council_sources import _seal_packet

    if base["entries"].keys() & dialogue["entries"].keys() or base["seats"].keys() != dialogue["seats"].keys():
        raise ValueError("Council evidence must have distinct passages for the same roster.")
    return _seal_packet({
        **{key: value for key, value in base.items() if key != "sha256"},
        DIALOGUE_BASE_SHA256: base["sha256"],
        "order": [*base["order"], *dialogue["order"]],
        "entries": {**base["entries"], **dialogue["entries"]},
        "seats": {seat: [*ids, *dialogue["seats"][seat]] for seat, ids in base["seats"].items()},
    })


def dialogue_base_packet(packet: dict) -> dict:
    """Recover the original packet without copying passage text into a second journal field."""
    if DIALOGUE_BASE_SHA256 not in packet:
        return packet
    base = {key: entry for key, entry in packet["entries"].items() if entry.get("origin") not in CONVERSATION_ORIGINS}
    return {
        **{key: value for key, value in packet.items() if key != DIALOGUE_BASE_SHA256},
        "sha256": packet[DIALOGUE_BASE_SHA256],
        "entries": base,
        "order": [key for key in packet["order"] if key in base],
        "seats": {seat: [key for key in ids if key in base] for seat, ids in packet["seats"].items()},
    }


def verify_dialogue_entries(entries: dict, conversation: str | None) -> None:
    if not entries or not conversation:
        raise ValueError("Conversation evidence requires a recorded private Council conversation.")
    scope = contract_digest({"conversation": conversation})
    required = {"turn_id", "closing_sequence", "engine", "conversation_sha256"}
    for key, entry in entries.items():
        if entry.get("origin") == "conversation_file":
            _verify_file_read_entry(key, entry, scope, required)
            continue
        proof = entry.get("dialogue")
        if not isinstance(proof, dict) or proof.keys() not in (required, required.union(_RANGE_FIELDS)):
            raise ValueError("The private Council dialogue source proof is invalid.")
        if proof["conversation_sha256"] != scope:
            raise ValueError("A dialogue receipt belongs to a different private Council conversation.")
        if (not isinstance(proof["turn_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", proof["turn_id"])
                or type(proof["closing_sequence"]) is not int or proof["closing_sequence"] < 2
                or proof["engine"] not in ("lite", "darwin") or not isinstance(entry.get("text"), str)):
            raise ValueError("The private Council dialogue source coordinates are invalid.")
        if "first_exchange_line" in proof:
            first, last = (proof[field] for field in _RANGE_FIELDS)
            if (type(first) is not int or type(last) is not int or not 1 <= first <= last
                    or last - first + 1 != len(entry["text"].splitlines()) or not entry["text"].strip()):
                raise ValueError("The private Council dialogue line range is invalid.")
        expected = _dialogue_entry(entry["text"], proof)
        if key != expected["entry_id"] or entry != expected:
            raise ValueError("The private Council dialogue entry differs from the admitted passage.")


def _verify_file_read_entry(key, entry, scope, required):
    from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT
    from wairu.sessions.saved_text_reads import valid_saved_text_source

    proof = entry.get("file_read")
    fields = required | {"historical", "receipt", "tool", "batch_index", "path", "revision", "first_line", "last_line"}
    if (not isinstance(proof, dict) or proof.keys() != fields or proof["conversation_sha256"] != scope
            or proof["historical"] is not True or proof["engine"] not in ("lite", "darwin")
            or not isinstance(proof["turn_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", proof["turn_id"])
            or any(type(proof[field]) is not int for field in ("receipt", "closing_sequence", "first_line", "last_line"))
            or not 1 < proof["receipt"] < proof["closing_sequence"]
            or not 1 <= proof["first_line"] <= proof["last_line"]
            or not valid_saved_text_source(proof["path"])
            or not isinstance(proof["revision"], str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", proof["revision"])):
        raise ValueError("The private Council file read provenance is invalid.")
    tool, batch = proof["tool"], proof["batch_index"]
    if not ((tool == "read_file_lines" and batch is None) or
            (tool == "read_file_ranges" and type(batch) is int and 1 <= batch <= READ_FILE_RANGES_LIMIT)):
        raise ValueError("The private Council file read batch coordinate is invalid.")
    text = entry.get("text")
    if (not isinstance(text, str) or not text.strip() or not text.endswith("\n")
            or len(text.splitlines()) != proof["last_line"] - proof["first_line"] + 1):
        raise ValueError("The private Council file read line range is invalid.")
    expected = _file_read_entry(text, proof)
    if key != expected["entry_id"] or entry != expected:
        raise ValueError("The private Council file read differs from the admitted range.")
