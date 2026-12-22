import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.sessions.darwin_dialogue import dialogue_cursor
from wairu.sessions.dialogue_lookup import DialogueLookupPolicy, dialogue_lookup_definition, lookup_dialogue
from wairu.sessions.journal import SessionJournal


def _turn(journal, workspace, parent, prompt, reply=None, *, engine="darwin", native=None):
    turn_id = uuid4().hex
    category = "darwin-interactive" if engine == "darwin" else "coding"
    opening = "darwin.opened" if engine == "darwin" else "turn.opened"
    closing = "darwin.completed" if engine == "darwin" else "turn.closed"
    events = {"stream": turn_id, "workspace": workspace, "parent": parent, "category": category}
    body = {"prompt": prompt, "display_prompt": prompt, "parent_session": parent, "llmcore_session_id": native}
    journal.append(**events, expected_tail=0, command="open", kind=opening, body=body)
    if reply is not None:
        journal.append(**events, expected_tail=1, command="close", kind=closing,
                       body={"response": reply, "session_id": native})
    return turn_id


def test_lookup_is_scoped_and_pageable_with_an_admission_boundary(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    workspace, parent, native = "/checkout", "operator-thread", "native-selected"
    secret = "opaque-dialogue-Q8f53"
    monkeypatch.setenv("LOOKUP_FIXTURE_TOKEN", secret)
    original = _turn(journal, workspace, parent, "Café decision", "Café decaf selected.")
    lite = _turn(journal, workspace, parent, "Café fixture", "Café forward.", engine="lite", native=native)
    private = _turn(journal, workspace, parent, "Café secret", f"Do not forward {secret}.")
    foreign = _turn(journal, "/other", parent, "Café wrong workspace", "Café ignored.")
    replaced = _turn(journal, workspace, parent, "Café archive", "Café superseded.", engine="lite", native="other-native")
    active = _turn(journal, workspace, parent, "Café current turn")
    later = _turn(journal, workspace, parent, "Café too late", "Café future.")
    scope = {"before_turn": active, "lite_session": native, "client": SimpleNamespace(config={}),
             "policy": DialogueLookupPolicy(candidates=3, limit=1, bytes=1024)}

    first = lookup_dialogue(journal, workspace, parent, query="CAFÉ", **scope)
    assert [row["turn_id"] for row in first["exchanges"]] == [lite]
    assert first["omitted_sensitive"] == 1 and first["next_before"] == lite
    assert "omit query" in first["navigation"]
    second = lookup_dialogue(journal, workspace, parent, query="café", older_than=lite, **scope)
    assert [row["turn_id"] for row in second["exchanges"]] == [original]
    assert second["next_before"] is None
    neighbors = lookup_dialogue(journal, workspace, parent, older_than=lite, **scope)
    assert [row["turn_id"] for row in neighbors["exchanges"]] == [original]
    for hidden in (private, foreign, replaced, later):
        assert not lookup_dialogue(journal, workspace, parent, turn_id=hidden, **scope)["exchanges"]
    assert secret not in json.dumps(first)
    owner = lookup_dialogue(journal, workspace, parent, turn_id=replaced)
    assert [row["turn_id"] for row in owner["exchanges"]] == [replaced]
    admission = scope["policy"].record(native)
    earlier_reader = dialogue_lookup_definition(
        journal, workspace, parent, before_turn=active, client=scope["client"], admission={**admission, "version": 1},
    )
    earlier_result = asyncio.run(earlier_reader.handler(query="CAFÉ"))
    assert "navigation" not in earlier_result
    assert earlier_result["exchanges"] == first["exchanges"]
    reader = dialogue_lookup_definition(
        journal, workspace, parent, before_turn=active, client=scope["client"], admission=admission,
    )
    assert asyncio.run(reader.handler(turn_id=lite, lines="5-5"))["lines"] == [
        {"number": 5, "text": "Café forward."},
    ]
    for hidden in (foreign, replaced, later, active):
        with pytest.raises(ValueError, match="settled exchange"):
            asyncio.run(reader.handler(turn_id=hidden, lines="1-1"))
    with pytest.raises(ValueError, match="recognized credential"):
        asyncio.run(reader.handler(turn_id=private, lines="1-1"))
    with pytest.raises(ValueError, match="no search query or earlier cursor"):
        asyncio.run(reader.handler(query="CAFÉ", turn_id=lite, lines="5-5"))


def test_large_matches_are_clipped_near_the_literal_and_page_budget(tmp_path):
    journal = SessionJournal(tmp_path)
    full = "古" * 5000 + "NAMED-ENTRY 831" + "語" * 6000
    _turn(journal, "/checkout", "older", "Check old setting", full)
    result = lookup_dialogue(journal, "/checkout", "older", query="named-entry", policy=DialogueLookupPolicy(bytes=1024))
    [entry] = result["exchanges"]
    assert entry["clipped"] and "NAMED-ENTRY 831" in entry["assistant"]
    assert len(json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode()) <= 1024


def test_native_lookup_recovers_exact_lines_behind_a_clipped_exchange(tmp_path):
    journal = SessionJournal(tmp_path)
    workspace, parent = "/checkout", "operator-thread"
    filler = ["Café archive. " * 12] * 12
    reference = "The approved value was 831 ms."
    reply = "\n".join([*filler, "NAMED-ENTRY", *filler, reference, *filler, "古" * 450])
    anchor = _turn(journal, workspace, parent, "Check old setting", reply)
    active = _turn(journal, workspace, parent, "What value did we approve?")
    admission = DialogueLookupPolicy(bytes=1024).record(parent)
    reader = dialogue_lookup_definition(journal, workspace, parent, before_turn=active, client=None, admission=admission)
    [entry] = asyncio.run(reader.handler(query="NAMED-ENTRY"))["exchanges"]
    assert entry["clipped"] and reference not in entry["assistant"]
    assert entry["match_line"] == 17 and entry["line_count"] == 43
    [reopened] = asyncio.run(reader.handler(turn_id=anchor))["exchanges"]
    assert reopened["clipped"] and reference not in reopened["assistant"]
    page = asyncio.run(reader.handler(turn_id=anchor, lines="30-30"))
    assert page["lines"] == [{"number": 30, "text": reference}]
    assert page["council_source"] == f"{anchor}@2:30-30"
    partial = asyncio.run(reader.handler(turn_id=anchor, lines="28-34"))
    assert partial["requested_end"] == 34
    assert [row["number"] for row in partial["lines"]] == list(range(28, partial["next_line"]))
    assert partial["council_source"] == f"{anchor}@2:28-{partial['next_line'] - 1}"
    assert {"number": 30, "text": reference} in partial["lines"]
    assert len(json.dumps(partial, ensure_ascii=False, separators=(",", ":")).encode()) < 1024
    continued = asyncio.run(reader.handler(turn_id=anchor, lines=f"{partial['next_line']}-34"))
    assert continued["lines"][0]["number"] == partial["next_line"]
    oversized = asyncio.run(reader.handler(turn_id=anchor, lines="43-43"))
    assert oversized["status"] == "line_too_large" and oversized["line"] == 43
    third_version = dialogue_lookup_definition(
        journal, workspace, parent, before_turn=active, client=None, admission={**admission, "version": 3},
    )
    with pytest.raises(ValueError, match="display byte allowance"):
        asyncio.run(third_version.handler(turn_id=anchor, lines="28-34"))
    for version in (1, 2):
        previous = dialogue_lookup_definition(
            journal, workspace, parent, before_turn=active, client=None, admission={**admission, "version": version},
        )
        assert "lines" not in previous.parameters
        [previous_entry] = asyncio.run(previous.handler(query="NAMED-ENTRY"))["exchanges"]
        assert "line_count" not in previous_entry and "match_line" not in previous_entry

    previous_file_reader = dialogue_lookup_definition(
        journal, workspace, parent, before_turn=active, client=None, admission={**admission, "version": 5},
    )
    assert "path" not in previous_file_reader.parameters["file_reads"]["properties"]
    with pytest.raises(ValueError, match="one exact turn_id"):
        asyncio.run(previous_file_reader.handler(file_reads={"path": "src/notes.txt"}))


def test_admission_cursor_changes_only_for_settled_dialogue_in_scope(tmp_path):
    journal = SessionJournal(tmp_path)
    workspace, parent, native = "/checkout", "operator-thread", "selected-native"
    scope = (journal, workspace, parent, native)
    assert dialogue_cursor(*scope) == ""

    darwin = _turn(journal, workspace, parent, "First decision", "Selected the first option.")
    assert dialogue_cursor(*scope) == f"{darwin}/2"

    _turn(journal, workspace, parent, "Still open")
    _turn(journal, workspace, "other-thread", "Parallel work", "Other conversation.")
    _turn(journal, "/other", parent, "Separate project", "Other workspace.")
    _turn(journal, workspace, parent, "Old native history", "Superseded.", engine="lite", native="retired-native")
    assert dialogue_cursor(*scope) == f"{darwin}/2"

    lite = _turn(journal, workspace, parent, "Second decision", "Selected the second option.", engine="lite", native=native)
    assert dialogue_cursor(*scope) == f"{lite}/2"
