"""Submission receipts share the native interactive admission boundary."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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


async def test_queued_goal_bind_respects_queue_revision_and_keeps_waiting_prompts(tmp_path):
    from wairu.sessions.conversation_goals import ConversationGoal

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    parent = "owner"
    anchor = _anchor(journal, workspace, parent)
    goal = ConversationGoal(journal, workspace, parent)
    added = goal.change_attached("add", None, "A queued objective", at=0)
    requested = goal.change_attached("start", None, None, at=added["at"])
    stale = goal.next_queued_round()
    withdrawn = goal.change_attached("withdraw", None, None, at=requested["at"])
    current = goal.change_attached("start", None, None, at=withdrawn["at"])
    with pytest.raises(JournalConflict, match="upcoming goals changed"):
        goal.change_attached("withdraw", None, None, at=requested["at"])
    with pytest.raises(ValueError, match="Withdraw the pending start"):
        goal.change_upcoming("edit", added["entries"][0]["id"], "Use a different objective")

    async def open_round(selection):
        turn = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
        await turn.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent)
        return turn

    with pytest.raises(JournalConflict, match="changed before the round opened"):
        await open_round(stale)
    selection = goal.next_queued_round()
    assert selection.turn_id != stale.turn_id and goal.queue_view() == current
    service = HostService(journal, workspace)
    receipt = service.call("turn.submit", {"anchor_turn_id": anchor, "command_id": uuid4().hex,
                                           "at": 2, "text": "Do this first"})
    assert goal.next_queued_round() is None
    with pytest.raises(JournalConflict, match="changed before the round opened"):
        await open_round(selection)
    submission = next_submission(journal, workspace, parent)
    assert receipt["turn_id"] == submission.turn_id and goal.queue_view() == current
    prompt = CodingReceipts(journal, workspace, submission.turn_id, parent=parent)
    await prompt.open_interactive(submission=submission, display_prompt=submission.text, llmcore_session_id=parent)
    assert goal.next_queued_round() is None
    await prompt.add("turn.closed", "", response="Done first")

    with pytest.raises(RuntimeError, match="lost before admission"):
        with journal.transaction(write=True) as db:
            goal.bind(db, selection, selection.turn_id, selection.text)
            raise RuntimeError("lost before admission")
    assert goal.queue_view() == current
    turn = await open_round(selection)
    assert turn.opened["goal_round"] == {"goal_id": selection.goal_id, "ordinal": 1}
    assert goal.queue_view() == {"at": current["at"] + 1, "entries": [], "start_requested": False, "goal": goal.read()}
    assert goal.read()["turn"] == turn.id and goal.next_queued_round() is None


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


async def test_mixed_submission_binds_history_mode_and_rejects_old_cursors(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    lite = _anchor(journal, workspace, "owner")
    darwin = uuid4().hex
    service = HostService(journal, workspace)
    legacy = {"anchor_turn_id": lite, "command_id": uuid4().hex, "at": 2, "text": "Previous draft."}
    first = service.call("turn.submit", legacy)
    scope = {"workspace": workspace, "parent": "owner", "category": "darwin-interactive", "stream": darwin}
    journal.append(**scope, expected_tail=0, command="open", kind="darwin.opened",
                   body={"display_prompt": "A newer prompt."})
    read_only = HostService(journal, workspace, read_only=True)
    target = {"anchor_turn_id": lite, "turn_id": darwin}
    assert read_only.call("turn.submit.target", {"anchor_turn_id": lite}) == {**target, "at": 3, "seq": 1, "state": "busy"}
    assert service.call("turn.submit", legacy) == {**first, "state": "superseded"}
    assert next_submission(journal, workspace, "owner") is None
    fresh = {"anchor_turn_id": darwin, "command_id": uuid4().hex, "at": 3, "text": "New draft.", "include_darwin": True}
    with pytest.raises(HostError) as busy:
        service.call("turn.submit", fresh)
    assert busy.value.error["code"] == "busy"
    journal.append(**scope, expected_tail=1, command="settle", kind="darwin.completed",
                   body={"response": "The newer answer."})
    assert read_only.call("turn.submit.target", {"anchor_turn_id": lite}) == {**target, "at": 4, "seq": 2, "state": "ready"}
    for params in (fresh, {**legacy, "command_id": uuid4().hex}):
        with pytest.raises(HostError) as stale:
            service.call("turn.submit", params)
        assert stale.value.error["code"] == "conflict"

    payload = {**fresh, "at": 4}
    queued = service.call("turn.submit", payload)
    assert queued["include_darwin"] is True
    assert read_only.call("turn.submit.target", {"anchor_turn_id": lite}) == {**target, "at": 4, "seq": 2, "state": "queued"}
    assert service.call("turn.submit", {**payload, "anchor_turn_id": lite}) == queued
    with pytest.raises(HostError) as mismatch:
        service.call("turn.submit", {**payload, "anchor_turn_id": lite, "include_darwin": False})
    assert mismatch.value.error["code"] == "conflict"
    request = next_submission(journal, workspace, "owner")
    assert request == next_submission(journal, workspace, "owner", engine="darwin")
    native = CodingReceipts(journal, workspace, request.turn_id, parent="owner")
    with pytest.raises(JournalConflict, match="superseded"):
        await native.open_interactive(submission=replace(request, include_darwin=False),
                                      display_prompt=request.text, llmcore_session_id="owner")
    await native.open_interactive(submission=request, display_prompt=request.text, llmcore_session_id="owner")
    assert service.call("turn.submit", payload) == {**queued, "state": "admitted"}
    assert read_only.call("turn.submit.target", {"anchor_turn_id": darwin}) == {
        "anchor_turn_id": darwin, "turn_id": native.id, "at": 5, "seq": 1, "state": "busy",
    }


async def test_darwin_submission_reopens_with_the_requested_response_schema(tmp_path):
    from wairu.sessions.darwin_recording import (
        INTERACTIVE_DARWIN_RECORDING,
        INTERACTIVE_DARWIN_RESPONSE_VERSION,
        DarwinRecording,
    )
    from wairu.sessions.darwin_response import DarwinResponse
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.response_schema import ResponseSchema

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    anchor = _anchor(journal, workspace, "owner")
    prompt = "Return a typed finding."
    schema = ResponseSchema({"type": "object", "required": ["finding"]})
    service = HostService(journal, workspace)
    command_id = uuid4().hex
    payload = {
        "anchor_turn_id": anchor, "command_id": command_id, "at": 2, "text": prompt,
        "include_darwin": True, "response_schema": schema.document,
    }
    queued = service.call("turn.submit", payload)
    request = next_submission(journal, workspace, "owner", engine="darwin")
    writer = JournalWriter(journal, workspace, "owner", INTERACTIVE_DARWIN_RECORDING, request.turn_id)
    recording = DarwinRecording(writer)
    route = FlyDarwinRoute("deepseek", "deepseek-chat", "0" * 64)
    opening = {"prompt": prompt, "display_prompt": prompt, "submission_id": command_id}
    with pytest.raises(JournalConflict, match="response schema differs"):
        await recording.open(opening, route, None, attached_submission=request)
    assert service.call("turn.submit", payload) == queued
    response = DarwinResponse(schema, "Use the requested schema.", "Repair the response.", False)
    await recording.open(
        {**opening, "response_contract": response.record}, route, None,
        attached_submission=request, version=INTERACTIVE_DARWIN_RESPONSE_VERSION,
    )
    recording.load()
    assert recording.opening["response_contract"]["schema"] == schema.record
    assert service.call("turn.submit", payload) == {**queued, "state": "admitted"}
    with journal.transaction(write=True) as db:
        db.execute("UPDATE coding_turn_submissions SET digest=? WHERE command_id=?", ("0" * 64, command_id))
    with pytest.raises(ValueError, match="differs from its companion submission"):
        recording.load()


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
