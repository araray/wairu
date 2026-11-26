"""Submission receipts share the native interactive admission boundary."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.turn_submissions import bind_submission, next_submission


def _anchor(journal, workspace, parent):
    turn = uuid4().hex
    for number, kind, body in (
        (1, "turn.opened", {"parent_session": parent, "display_prompt": "Previous prompt"}),
        (2, "turn.closed", {"response": "Previous answer"}),
    ):
        journal.append(
            stream=turn, workspace=workspace, parent=parent, category="coding", expected_tail=number - 1,
            command=str(number), kind=kind, body=body,
        )
    return turn


async def test_prompt_is_deduplicated_scoped_and_bound_atomically(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    anchor = _anchor(journal, workspace, "owner")
    other = _anchor(journal, workspace, "other")
    remote = _anchor(journal, workspace + "/different", "owner")
    service = HostService(journal, workspace)
    read_only = HostService(journal, workspace, read_only=True)
    command = uuid4().hex
    target = {"anchor_turn_id": anchor, "command_id": command}
    payload = {**target, "at": 2, "text": "/literal chat prompt\nsecond line"}

    def submit(params):
        return service.call("turn.submit", params)

    def status():
        return read_only.call("turn.submit.status", target)

    with pytest.raises(HostError) as forbidden:
        read_only.call("turn.submit", payload)
    assert forbidden.value.error["code"] == "forbidden"
    for changed in ({"anchor_turn_id": remote}, {"text": ""}, {"text": "😀" * 8193}):
        with pytest.raises(HostError) as error:
            submit({**payload, **changed})
        assert error.value.error["code"] in ("not_found", "invalid_params")
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(submit, (payload, payload))
    assert first == second == status() and first["state"] == "queued"
    assert "text" not in first
    for root in (other, remote):
        with pytest.raises(HostError) as outside:
            read_only.call("turn.submit.status", {**target, "anchor_turn_id": root})
        assert outside.value.error["code"] == "not_found"
    with pytest.raises(HostError) as changed:
        submit({**payload, "text": "Different"})
    assert changed.value.error["code"] == "conflict"
    with pytest.raises(HostError) as busy:
        submit({**payload, "command_id": uuid4().hex})
    assert busy.value.error["code"] == "busy"
    request = next_submission(journal, workspace, "owner")
    assert request.text == payload["text"]

    with pytest.raises(RuntimeError, match="roll back before native receipt"):
        with journal.transaction(write=True) as db:
            bind_submission(db, workspace, "owner", request.turn_id, request.text, request)
            raise RuntimeError("roll back before native receipt")
    assert status() == first

    turn = CodingReceipts(journal, workspace, request.turn_id, parent="owner")
    with pytest.raises(JournalConflict, match="superseded"):
        await turn.open_interactive(submission=request, llmcore_session_id="owner", display_prompt="Changed")
    assert status() == first
    await turn.open_interactive(
        submission=request, llmcore_session_id="owner", display_prompt=request.text, prompt=request.text,
    )
    assert status() == submit(payload) == {**first, "state": "admitted"}
    assert next_submission(journal, workspace, "owner") is None
    turn.load()
    assert turn.opened["submission_id"] == command and turn.opened["display_prompt"] == payload["text"]
    with journal.transaction() as db:
        assert db.execute("SELECT text FROM coding_turn_submissions WHERE turn_id=?", (turn.id,)).fetchone()[0] is None


async def test_native_prompt_supersedes_a_queued_draft_and_stale_positions_do_not_enqueue(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    anchor = _anchor(journal, workspace, "owner")
    service = HostService(journal, workspace)
    command = uuid4().hex
    target = {"anchor_turn_id": anchor, "command_id": command}
    payload = {**target, "at": 2, "text": "Waiting in the attached terminal"}
    queued = service.call("turn.submit", payload)

    local = CodingReceipts(journal, workspace, parent="owner")
    await local.open_interactive(llmcore_session_id="owner", display_prompt="Local prompt", prompt="Local prompt")
    await local.add("turn.closed", "", response="Local response")
    assert service.call("turn.submit.status", target) == {**queued, "state": "superseded"}
    assert service.call("turn.submit", payload) == {**queued, "state": "superseded"}
    assert next_submission(journal, workspace, "owner") is None
    fresh = {**payload, "command_id": uuid4().hex}
    with pytest.raises(HostError) as stale:
        service.call("turn.submit", fresh)
    assert stale.value.error["code"] == "conflict"
    assert service.call("turn.submit", {**fresh, "at": 4})["state"] == "queued"


async def test_response_schema_is_part_of_submission_identity_and_native_admission(tmp_path):
    from wairu.sessions.response_schema import ResponseSchema

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    anchor = _anchor(journal, workspace, "owner")
    service = HostService(journal, workspace)
    document = {"type": "null", "description": "private schema annotation"}
    command = uuid4().hex
    payload = {"anchor_turn_id": anchor, "command_id": command, "at": 2, "text": "Return a value."}
    with pytest.raises(HostError) as invalid:
        service.call("turn.submit", {**payload, "response_schema": {"$ref": "https://invalid.example/schema"}})
    assert invalid.value.error["code"] == "invalid_params"

    queued = service.call("turn.submit", {**payload, "response_schema": document})
    assert queued["response_schema_sha256"] == ResponseSchema(document).digest and "response_schema" not in queued
    with pytest.raises(HostError) as conflict:
        service.call("turn.submit", payload)
    assert conflict.value.error["code"] == "conflict"
    request = next_submission(journal, workspace, "owner")
    turn = CodingReceipts(journal, workspace, request.turn_id, parent="owner")
    fields = {"llmcore_session_id": "owner", "display_prompt": request.text, "prompt": request.text}
    with pytest.raises(JournalConflict, match="queued response schema differs"):
        await turn.open_interactive(submission=request, **fields)
    await turn.open_interactive(submission=request, **fields, response_schema=request.response_schema,
                                response_repair_instruction="Return matching JSON.")
    assert service.call("turn.submit", {**payload, "response_schema": document}) == {**queued, "state": "admitted"}
    with journal.transaction() as db:
        row = db.execute("SELECT record FROM coding_turn_submission_schemas WHERE turn_id=?", (request.turn_id,)).fetchone()
        assert row["record"] is None
