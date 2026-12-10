"""Give individually selected settled exchanges to private Council seats."""

from __future__ import annotations

import re
from uuid import UUID

from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_commands import approval_evidence_allowed

DIALOGUE_SCHEMA = "wairu.council.dialogue-passages.v1"
_SELECTOR = re.compile(r"([\w.-]+)=([0-9a-fA-F-]{32,36})@([1-9][0-9]{0,17})")


def dialogue_reference(entry: dict) -> dict:
    proof = entry["dialogue"]
    return {key: proof[key] for key in ("turn_id", "closing_sequence", "engine")}


def _dialogue_entry(text: str, proof: dict) -> dict:
    from wairu.sessions.council_sources import _file_entry, passage_type

    source = f"dialogue:{proof['turn_id']}@{proof['closing_sequence']}"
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
            raise ValueError("Use --cite-dialogue SEAT=TURN@CLOSING_SEQUENCE.")
        seat, turn, closing = match.groups()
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
            saved[turn] = matches[0]
        exchange = saved[turn]
        if exchange["sequence"] != sequence:
            raise ValueError("The selected dialogue closing sequence differs from the saved exchange.")
        text = f"User\n{exchange['prompt']}\n\nAssistant\n{exchange['response']}"
        if len(text.encode("utf-8")) > max_bytes:
            raise ValueError("A selected exchange exceeds the configured Council source byte allowance.")
        if not approval_evidence_allowed(client, text):
            raise ValueError("A selected exchange contains a recognized credential.")
        proof = {"turn_id": turn, "closing_sequence": sequence, "engine": exchange["engine"],
                 "conversation_sha256": contract_digest({"conversation": conversation})}
        entry = _dialogue_entry(text, proof)
        key = entry["entry_id"]
        if key in grants[seat]:
            raise ValueError("Grant an exchange only once per Council seat.")
        entries[key] = entry
        grants[seat].append(key)
    return _packet(None, list(entries), entries, grants, schema=DIALOGUE_SCHEMA)


def verify_dialogue_entries(packet: dict, conversation: str | None) -> None:
    if packet["commit"] is not None or not conversation:
        raise ValueError("Conversation evidence requires a recorded private Council conversation.")
    scope = contract_digest({"conversation": conversation})
    for key, entry in packet["entries"].items():
        proof = entry.get("dialogue")
        if not isinstance(proof, dict) or proof.keys() != {"turn_id", "closing_sequence", "engine", "conversation_sha256"}:
            raise ValueError("The private Council dialogue source proof is invalid.")
        if proof["conversation_sha256"] != scope:
            raise ValueError("A dialogue receipt belongs to a different private Council conversation.")
        if (not isinstance(proof["turn_id"], str) or not re.fullmatch(r"[0-9a-f]{32}", proof["turn_id"])
                or type(proof["closing_sequence"]) is not int or proof["closing_sequence"] < 2
                or proof["engine"] not in ("lite", "darwin") or not isinstance(entry.get("text"), str)):
            raise ValueError("The private Council dialogue source coordinates are invalid.")
        expected = _dialogue_entry(entry["text"], proof)
        if key != expected["entry_id"] or entry != expected:
            raise ValueError("The private Council dialogue entry differs from the admitted passage.")
