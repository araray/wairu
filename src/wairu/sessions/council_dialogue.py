"""Give individually selected settled exchanges to private Council seats."""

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
DIALOGUE_BASE_SHA256 = "dialogue_base_sha256"
_SELECTOR = re.compile(r"([\w.-]+)=([0-9a-fA-F-]{32,36})@([1-9][0-9]{0,17})(?::([^:]+))?")
_RANGE_FIELDS = ("first_exchange_line", "last_exchange_line")


def dialogue_reference(entry: dict, *, excerpt_line: int | None = None) -> dict:
    proof = entry["dialogue"]
    reference = {key: proof[key] for key in ("turn_id", "closing_sequence", "engine", *_RANGE_FIELDS) if key in proof}
    if excerpt_line is not None and "first_exchange_line" in proof:
        reference["exchange_line"] = proof["first_exchange_line"] + excerpt_line - 1
    return reference


def _dialogue_entry(text: str, proof: dict) -> dict:
    from wairu.sessions.council_sources import _file_entry, passage_type

    source = f"dialogue:{proof['turn_id']}@{proof['closing_sequence']}"
    if "first_exchange_line" in proof:
        source += f":{proof['first_exchange_line']}-{proof['last_exchange_line']}"
    revision = "sha256:" + contract_digest({"dialogue": proof, "text": text})
    span = passage_type()(source, revision, 0, len(text.encode("utf-8")), text)
    return {**_file_entry(span), "origin": "dialogue", "dialogue": proof}


def freeze_dialogue_sources(journal, workspace: str, conversation: str, specs: list[str], seats: list[str],
                            max_bytes: int, *, client=None) -> dict:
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
    return _packet(None, list(entries), entries, grants, schema=DIALOGUE_SCHEMA)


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
    base = {key: entry for key, entry in packet["entries"].items() if entry.get("origin") != "dialogue"}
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
