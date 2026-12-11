"""Background question windows and their shared conversation inbox."""

import asyncio
import sqlite3
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions import background_questions as background
from wairu.sessions import user_questions as questions
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal

ANSWER = {"answers": [{"id": "note", "answer": {"text": "Include the migration note."}}]}


async def opened_question(path, wait_seconds=0, *, parent="owner", journal=None, answer_window_seconds=10,
                          question_text="Which note should I include?"):
    journal, workspace = journal or SessionJournal(path / "journal"), str(path)
    turn = CodingReceipts(journal, workspace, parent=parent)
    await turn.open_interactive(
        llmcore_session_id=parent, display_prompt="Start", interactive_questions=True, question_version=3,
    )
    with pytest.raises(sqlite3.IntegrityError, match="Background questions require a compatible owner"):
        await turn.add("attempt.started", "old-owner", step=0, interactive_questions=True, question_version=2)
    await turn.add("attempt.started", "0", step=0, **turn.question_markers)
    call = {"id": "background", "name": questions.BACKGROUND_QUESTION_TOOL_NAME, "arguments": {
        "questions": [{"id": "note", "question": question_text}],
        "timeout_seconds": wait_seconds, "answer_window_seconds": answer_window_seconds,
    }}
    await turn.add("attempt.settled", "0", step=0, calls=[call], text="", history="proof")
    spec = questions.question_spec(call["arguments"], background=True)
    return turn, call, spec


async def close_question(turn, call, feedback):
    await turn.add_call("tool.result", 0, call["id"], result={
        "tool_name": call["name"], "call_id": call["id"], "success": True, "result": feedback,
    }, executed=True, pending=None)
    await turn.add("turn.closed", "", response="Origin settled", **turn.question_markers)


async def test_background_answer_reserves_one_successor_and_survives_local_turn(tmp_path):
    turn, call, spec = await opened_question(tmp_path)
    host = HostService(turn.journal, turn.workspace)
    observer = HostService(turn.journal, turn.workspace, read_only=True)
    payload = await questions.wait_for_question(turn, 0, call, spec, None)
    assert payload["state"] == "pending" and payload["questions"] == [{"id": "note", "state": "pending"}]
    address = {"turn_id": turn.id, "question_id": payload["question_id"]}
    window = observer.call("question.background.read", address)
    assert window["state"] == "open" and window["stage"] == "background"
    assert window["at"] == turn.tail and window["answer_deadline_ms"] == window["deadline_ms"] + 10_000
    listing = observer.call("question.background.list", {"anchor_turn_id": turn.id})
    assert [row["question_id"] for row in listing["questions"]] == [address["question_id"]]
    frame = {**address, "at": window["at"], "command_id": uuid4().hex, "answer": ANSWER}
    with pytest.raises(HostError) as denied:
        observer.call("question.background.answer", frame)
    assert denied.value.error["code"] == "forbidden"
    rival = {**frame, "command_id": uuid4().hex}
    decisions = await asyncio.gather(
        *(asyncio.to_thread(host.call, "question.background.answer", candidate) for candidate in (frame, rival)),
        return_exceptions=True,
    )
    [queued] = [decision for decision in decisions if isinstance(decision, dict)]
    [conflict] = [decision for decision in decisions if isinstance(decision, HostError)]
    assert conflict.error["code"] == "conflict"
    frame = frame if frame["command_id"] == queued["command_id"] else rival
    assert queued == host.call("question.background.answer", frame) and queued["state"] == "queued"
    assert "answer" not in queued and not background.next_background_followup(turn.journal, turn.workspace, turn.parent)
    await close_question(turn, call, payload)

    local = CodingReceipts(turn.journal, turn.workspace, parent=turn.parent)
    await local.open_interactive(llmcore_session_id="owner", display_prompt="Local draft")
    assert not background.next_background_followup(turn.journal, turn.workspace, turn.parent)
    await local.add("turn.closed", "", response="Local work finished")
    followup = background.next_background_followup(turn.journal, turn.workspace, turn.parent)
    assert followup.turn_id == queued["followup_turn_id"] and "Include the migration note." in followup.text
    successor = CodingReceipts(turn.journal, turn.workspace, followup.turn_id, parent=turn.parent)
    with pytest.raises(JournalConflict):
        await successor.open_interactive(llmcore_session_id="owner", display_prompt="Changed", submission=followup)
    assert host.call("question.background.answer", frame) == queued
    await successor.open_interactive(llmcore_session_id="owner", display_prompt=followup.text, submission=followup)
    successor.load()
    assert successor.opened["background_reply"] == followup.provenance
    assert host.call("question.background.answer", frame)["state"] == "admitted"
    assert not background.next_background_followup(turn.journal, turn.workspace, turn.parent)


@pytest.mark.parametrize("end", ["withdrawn", "expired", "interrupted"])
async def test_late_authority_closes_after_withdrawal_expiry_or_origin_stop(tmp_path, monkeypatch, end):
    turn, call, spec = await opened_question(tmp_path)
    payload = await questions.wait_for_question(turn, 0, call, spec, None)
    host = HostService(turn.journal, turn.workspace)
    address = {"turn_id": turn.id, "question_id": payload["question_id"]}
    rev = host.call("question.background.read", address)["at"]
    if end == "withdrawn":
        await close_question(turn, call, payload)
        command = {**address, "at": rev, "command_id": uuid4().hex}
        assert host.call("question.background.withdraw", command) == host.call("question.background.withdraw", command)
    elif end == "expired":
        await close_question(turn, call, payload)
        monkeypatch.setattr(background, "now_ms", lambda: payload["answer_deadline_ms"])
    else:
        host.call("turn.cancel", {"turn_id": turn.id, "command_id": uuid4().hex, "at": turn.tail})
    assert host.call("question.background.read", address)["state"] == end
    with pytest.raises(HostError) as denied:
        host.call("question.background.answer", {**address, "at": rev, "command_id": uuid4().hex, "answer": ANSWER})
    assert denied.value.error["code"] == "conflict"
    assert not background.next_background_followup(turn.journal, turn.workspace, turn.parent)


async def test_timed_background_question_keeps_a_foreground_answer_native(tmp_path):
    turn, call, spec = await opened_question(tmp_path, wait_seconds=60)
    host = HostService(turn.journal, turn.workspace)
    request = questions.question_request(turn.id, 0, call, spec, questions.now_ms())
    await turn.add("question.background.requested", turn.call_key(0, call["id"]), **request)
    page = host.call("question.background.page", {"turn_id": turn.id, "limit": 1})
    assert page["foreground"]["question_id"] == request["question_id"] and page["questions"] == []
    frame = {"turn_id": turn.id, "question_id": request["question_id"], "at": turn.tail,
             "command_id": uuid4().hex, "answer": ANSWER}
    receipt = host.call("question.background.answer", frame)
    assert receipt["stage"] == "foreground" and receipt["state"] == "answered"
    payload = await questions.wait_for_question(turn, 0, call, spec, None)
    assert payload["questions"] == [{**ANSWER["answers"][0], "state": "answered"}]
    await close_question(turn, call, payload)
    assert host.call("question.background.answer", frame) == receipt
    assert not background.next_background_followup(turn.journal, turn.workspace, turn.parent)


async def test_background_offer_pages_fence_births_and_enforce_live_scope(tmp_path, monkeypatch):
    # This fixture compares cursor boundaries across many writes. The separate
    # expiry cases advance the clock explicitly.
    stamp = questions.now_ms()
    monkeypatch.setattr(questions, "now_ms", lambda: stamp)
    monkeypatch.setattr(background, "now_ms", lambda: stamp)

    async def window(*, parent="owner"):
        turn, call, spec = await opened_question(tmp_path, parent=parent)
        payload = await questions.wait_for_question(turn, 0, call, spec, None)
        await close_question(turn, call, payload)
        return turn, payload["question_id"]

    windows = [await window() for _ in range(19)]
    anchor = windows[0][0]
    host = HostService(anchor.journal, anchor.workspace)
    observer = HostService(anchor.journal, anchor.workspace, read_only=True)
    store = background.ConversationQuestions(anchor.journal, anchor.workspace, anchor.parent)
    scope = {"anchor_turn_id": anchor.id}
    first = observer.call("question.background.page", {**scope, "limit": 8})
    assert first == store.page(limit=8) and first["foreground"] is None
    assert [item["question_id"] for item in first["questions"]] == [identifier for _, identifier in windows[:8]]
    legacy = observer.call("question.background.list", scope)
    assert len(legacy["questions"]) == 16 and legacy["has_more"]

    removed, removed_id = windows[9]
    offer = store.read(removed.id, removed_id)
    assert store.withdraw(offer, uuid4().hex)["state"] == "withdrawn"
    extra, extra_id = await window()
    foreign, foreign_id = await window(parent="foreign")
    after = first["next_after"]
    seen = []
    while after is not None:
        page = observer.call("question.background.page", {**scope, "through": first["through"], "after": after, "limit": 8})
        assert page["through"] == first["through"] and len(page["questions"]) <= 8
        seen.extend(row["question_id"] for row in page["questions"])
        after = page["next_after"]
    assert seen == [identifier for _, identifier in windows[8:] if identifier != removed_id]
    assert [row["question_id"] for row in host.call(
        "question.background.page", {"turn_id": extra.id},
    )["questions"]] == [extra_id]
    with pytest.raises(HostError):
        observer.call("question.background.page", {**scope, "through": first["through"], "after": first["through"] + 1})
    with pytest.raises(ValueError, match="unavailable in this conversation"):
        store.read(foreign.id, foreign_id)


async def test_owner_returning_after_both_deadlines_reports_expired(tmp_path, monkeypatch):
    turn, call, spec = await opened_question(tmp_path, wait_seconds=5)
    request = questions.question_request(turn.id, 0, call, spec, questions.now_ms())
    await turn.add("question.background.requested", turn.call_key(0, call["id"]), **request)
    turn.load()
    monkeypatch.setattr(questions, "now_ms", lambda: request["deadline_ms"] + 10_000)
    result = await questions.wait_for_question(turn, 0, call, spec, None)
    assert result == {"question_id": request["question_id"], "state": "expired",
                      "questions": [{"id": "note", "state": "unanswered"}]}
    host = HostService(turn.journal, turn.workspace)
    assert host.call("question.background.list", {"turn_id": turn.id})["questions"] == []
