"""Qualify question admission, answers, expiry and competing cancellation."""

import asyncio
import sqlite3
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions import user_questions as questions
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal


async def _opened_question(path):
    journal, workspace = SessionJournal(path / "journal"), str(path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", interactive_questions=True)
    with pytest.raises(sqlite3.IntegrityError, match="compatible owner"):
        await turn.add("attempt.started", "legacy", step=0)
    await turn.add("attempt.started", "0", step=0, interactive_questions=True)
    call = {"id": "ask", "name": questions.QUESTION_TOOL_NAME, "arguments": {
        "question": "Which report do you want?", "allow_text": True, "timeout_seconds": 5,
        "choices": [{"id": "brief", "label": "Brief"}, {"id": "full", "label": "Full"}],
    }}
    await turn.add("attempt.settled", "0", step=0, calls=[call], text="", history="proof")
    spec = questions.question_spec(call["arguments"])
    body = questions.question_request(turn.id, 0, call, spec, questions.now_ms())
    await turn.add("question.requested", turn.call_key(0, call["id"]), **body)
    return turn, body


async def test_scoped_first_answer_wins_and_exact_retry_is_redacted(tmp_path):
    turn, body = await _opened_question(tmp_path)
    host = HostService(turn.journal, turn.workspace)
    observer = HostService(turn.journal, turn.workspace, read_only=True)
    coordinates = {"turn_id": turn.id, "question_id": body["question_id"]}
    pending = observer.call("question.pending", {"anchor_turn_id": turn.id})["question"]
    assert pending == {**body, "at": turn.tail, "state": "pending"}
    first = {**coordinates, "at": turn.tail, "command_id": uuid4().hex, "answer": {"choice_id": "brief"}}
    with pytest.raises(HostError) as forbidden:
        observer.call("question.answer", first)
    assert forbidden.value.error["code"] == "forbidden"
    with pytest.raises(HostError) as scoped:
        HostService(turn.journal, "/elsewhere").call("question.read", coordinates)
    assert scoped.value.error["code"] == "not_found"
    with pytest.raises(HostError) as stale:
        host.call("question.answer", {**first, "at": turn.tail - 1})
    assert stale.value.error["code"] == "conflict"
    with pytest.raises(HostError) as invalid:
        host.call("question.answer", {**first, "answer": {"choice_id": "unknown"}})
    assert invalid.value.error["code"] == "rejected"

    other = {**first, "command_id": uuid4().hex, "answer": {"text": "Summary only"}}
    responses = await asyncio.gather(
        *(asyncio.to_thread(host.call, "question.answer", frame) for frame in (first, other)), return_exceptions=True,
    )
    [accepted] = [item for item in responses if isinstance(item, dict)]
    [conflict] = [item for item in responses if isinstance(item, HostError)]
    assert conflict.error["code"] == "conflict"
    chosen = first if accepted["command_id"] == first["command_id"] else other
    assert host.call("question.answer", chosen) == accepted == observer.call("question.read", coordinates)
    assert "answer" not in accepted and accepted["state"] == "answered"
    assert observer.call("question.pending", {"turn_id": turn.id}) == {"question": None}
    turn.load()
    assert turn.question_resolutions["0/ask"]["answer"] == chosen["answer"]


@pytest.mark.parametrize("end", ["expiry", "cancel"])
async def test_unanswered_question_respects_its_deadline_and_stop(tmp_path, monkeypatch, end):
    turn, body = await _opened_question(tmp_path)
    host = HostService(turn.journal, turn.workspace)
    coordinates = {"turn_id": turn.id, "question_id": body["question_id"]}
    attempt = {**coordinates, "at": turn.tail, "command_id": uuid4().hex, "answer": {"choice_id": "brief"}}
    if end == "cancel":
        host.call("turn.cancel", {"turn_id": turn.id, "command_id": uuid4().hex, "at": turn.tail})
        assert host.call("question.read", coordinates)["state"] == "interrupted"
    else:
        monkeypatch.setattr(questions, "now_ms", lambda: body["deadline_ms"])
        assert host.call("question.read", coordinates)["state"] == "expiring"

    with pytest.raises(HostError) as late:
        host.call("question.answer", attempt)
    assert late.value.error["code"] == "conflict"
    if end == "expiry":
        payload = await questions.wait_for_question(turn, 0, {"id": "ask"}, None, None)
        assert payload == {"question_id": body["question_id"], "state": "expired"}
        assert host.call("question.read", coordinates)["state"] == "expired"
    else:
        turn.load()
        assert not turn.question_resolutions
