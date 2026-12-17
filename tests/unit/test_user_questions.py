"""Qualify question admission, answers, expiry and competing cancellation."""

import asyncio
import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions import user_questions as questions
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.darwin_questions import DARWIN_QUESTION_POLICY, DarwinQuestions
from wairu.sessions.journal import SessionJournal


def test_darwin_carries_complete_committed_answers_within_the_saved_phase_limit():
    from llmcore.models import Message, Role

    limit = 450
    policy = {"context_bytes": limit}
    recording = SimpleNamespace(
        opening={DARWIN_QUESTION_POLICY: policy}, extra={"iteration": 2}, questions={}, question_resolutions={},
    )

    def add(identifier, iteration, state, label):
        request = {"question_id": identifier, "iteration": iteration, "question": f"Use {label}?",
                   "choices": [{"id": "selected", "label": label}, {"id": "omit", "label": "Unselected"}]}
        recording.questions[identifier] = request
        recording.question_resolutions[identifier] = {"question_id": identifier, "state": state,
                                                       **({"answer": {"choice_id": "selected"}} if state == "answered" else {})}

    add("prior", 1, "answered", "Earlier layout")
    add("expired", 2, "expired", "Expired layout")
    add("newest", 2, "answered", "Revised café layout")
    add("future", 3, "answered", "Future layout")
    messages = [Message(role=Role.USER, content="Current phase")]
    host = DarwinQuestions(recording)
    state = SimpleNamespace(iterations=[])
    projected = host.phase_context(messages, state, "think")
    suffix = projected[0].content.removeprefix(messages[0].content)
    assert len(suffix.encode()) <= limit
    payload = json.loads(suffix.splitlines()[-1])
    assert payload["question_id"] == "newest"
    assert payload["questions"] == [{
        "question": "Use Revised café layout?", "answer": {"choice_id": "selected"},
        "selected_choices": [{"id": "selected", "label": "Revised café layout"}],
    }]
    assert not any(label in suffix for label in ("Earlier layout", "Expired layout", "Future layout", "Unselected"))
    policy["context_bytes"] = len(suffix.encode()) - 1
    assert host.phase_context(messages, state, "think") is messages
    policy["context_bytes"] = 0
    assert host.phase_context(messages, state, "think") is messages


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
        payload = await questions.wait_for_question(turn, 0, {"id": "ask", "name": questions.QUESTION_TOOL_NAME}, None, None)
        assert payload == {"question_id": body["question_id"], "state": "expired"}
        assert host.call("question.read", coordinates)["state"] == "expired"
    else:
        turn.load()
        assert not turn.question_resolutions


@pytest.mark.parametrize("end", ["expiry", "cancel"])
async def test_headless_question_rejects_out_of_scope_and_late_answers(tmp_path, monkeypatch, end):
    from wairu.sessions.turn_cancellation import cancel_headless_turn

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace)
    await turn.add("turn.opened", "", version=2, prompt="Work", binding="profile",
                   headless_cancellation=True, headless_pause=True,
                   headless_questions=True, question_version=questions.QUESTION_FORM_VERSION)
    await turn.add("attempt.started", "0", step=0, **turn.question_markers)
    call = {"id": "ask", "name": questions.QUESTION_TOOL_NAME, "arguments": {
        "question": "Which board?", "allow_text": True, "timeout_seconds": 5,
    }}
    await turn.add("attempt.settled", "0", step=0, calls=[call], text="", history="proof")
    spec = questions.question_spec(call["arguments"])
    request = questions.question_request(turn.id, 0, call, spec, questions.now_ms())
    await turn.add("question.requested", turn.call_key(0, call["id"]), **request)
    revision, question_id = turn.tail, request["question_id"]
    with pytest.raises(ValueError, match="in this workspace"):
        questions.read_headless_question(journal, str(tmp_path / "elsewhere"), turn.id, question_id)
    if end == "cancel":
        await cancel_headless_turn(journal, workspace, turn.id, uuid4().hex, revision)
        waiting, reason = "interrupted", "stopping or has ended"
    else:
        monkeypatch.setattr(questions, "now_ms", lambda: request["deadline_ms"])
        waiting, reason = "expiring", "deadline passed"
    assert questions.read_headless_question(journal, workspace, turn.id, question_id)["state"] == waiting
    with pytest.raises(ValueError, match=reason):
        questions.answer_headless_question(journal, workspace, turn.id, question_id, revision, uuid4().hex,
                                          {"text": "Late feedback"})
    if end == "expiry":
        assert await questions.wait_for_question(turn, 0, call, spec, None) == {
            "question_id": question_id, "state": "expired",
        }
    else:
        turn.load()
        assert not turn.question_resolutions


FORM = {"questions": [
    {"id": "sections", "question": "Which sections?", "multi_select": True,
     "choices": [{"id": "intro", "label": "Introduction"}, {"id": "checks", "label": "Checks"}]},
    {"id": "note", "question": "What note should I add?"},
]}


@pytest.mark.parametrize("bad", [
    {"questions": [FORM["questions"][0]]},
    {"questions": [FORM["questions"][0], FORM["questions"][0]]},
    {"questions": [FORM["questions"][0], {**FORM["questions"][1], "multi_select": True}]},
])
def test_form_requires_unique_well_typed_items(bad):
    with pytest.raises(ValueError):
        questions.question_spec(bad, form=True)


def test_form_draft_retains_each_typed_answer_when_navigating():
    spec = questions.question_spec(FORM, form=True)
    request = questions.question_request(uuid4().hex, 0, {"id": "form"}, spec, questions.now_ms())
    draft = questions.QuestionFormDraft(request)
    token = draft.token
    with pytest.raises(ValueError, match="Answer every"):
        draft.apply(f"/submit {token}")
    with pytest.raises(ValueError, match="distinct IDs"):
        draft.apply(f"/choose {token} sections intro intro")
    assert draft.apply(f"/choose {token} sections checks intro") is None
    assert draft.apply(f"/next {token}") is None
    with pytest.raises(ValueError, match="current question ID"):
        draft.apply(f"/choose {token} sections intro")
    assert draft.apply(f"/answer {token} note See the full report.") is None
    assert draft.apply(f"/back {token}", writable=False) is None
    assert "[x] intro" in draft.describe() and "[x] checks" in draft.describe()
    with pytest.raises(ValueError, match="read-only"):
        draft.apply(f"/submit {token}", writable=False)
    assert draft.apply(f"/submit {token}") == {"answers": [
        {"id": "sections", "answer": {"choice_ids": ["checks", "intro"]}},
        {"id": "note", "answer": {"text": "See the full report."}},
    ]}


@pytest.mark.parametrize("settle", ["answered", "expired"])
async def test_form_admits_one_atomic_resolution_in_its_own_protocol(tmp_path, monkeypatch, settle):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(
        llmcore_session_id="owner", display_prompt="Start", interactive_questions=True, question_version=2,
    )
    with pytest.raises(sqlite3.IntegrityError, match="forms require a compatible owner"):
        await turn.add("attempt.started", "single-version", step=0, interactive_questions=True)
    await turn.add("attempt.started", "0", step=0, **turn.question_markers)
    call = {"id": "form", "name": questions.QUESTION_FORM_TOOL_NAME, "arguments": FORM}
    await turn.add("attempt.settled", "0", step=0, calls=[call], text="", history="proof")
    spec = questions.question_spec(FORM, form=True)
    request = questions.question_request(turn.id, 0, call, spec, questions.now_ms())
    await turn.add("question.form.requested", turn.call_key(0, call["id"]), **request)

    host = HostService(journal, workspace)
    observer = HostService(journal, workspace, read_only=True)
    params = {"turn_id": turn.id}
    pending = observer.call("question.form.pending", params)["question"]
    assert pending == {**request, "at": turn.tail, "state": "pending"}
    assert observer.call("question.pending", params)["question"] is None
    assert "question.form.answer" not in observer.capabilities

    answers = [
        {"id": "sections", "answer": {"choice_ids": ["intro", "checks"]}},
        {"id": "note", "answer": {"text": "A private note"}},
    ]
    coords = {**params, "question_id": request["question_id"]}
    command = {**coords, "at": pending["at"], "command_id": uuid4().hex}
    for invalid in (answers[:1], list(reversed(answers)), [answers[0], answers[0]]):
        with pytest.raises(HostError) as rejected:
            host.call("question.form.answer", {**command, "answer": {"answers": invalid}})
        assert rejected.value.error["code"] == "rejected"
    with pytest.raises(HostError) as wrong_protocol:
        host.call("question.answer", {**command, "answer": {"answers": answers}})
    assert wrong_protocol.value.error["code"] == "conflict"
    if settle == "answered":
        frame = {**command, "answer": {"answers": answers}}
        accepted = host.call("question.form.answer", frame)
        assert host.call("question.form.answer", frame) == accepted
        assert observer.call("question.form.read", coords) == accepted
        assert "answer" not in accepted
    else:
        monkeypatch.setattr(questions, "now_ms", lambda: request["deadline_ms"])

    feedback = await questions.wait_for_question(turn, 0, call, spec, None)
    assert feedback["state"] == settle
    expected = ([{**entry, "state": "answered"} for entry in answers] if settle == "answered"
                else [{"id": item["id"], "state": "unanswered"} for item in FORM["questions"]])
    assert feedback["questions"] == expected
    await turn.add_call("tool.result", 0, call["id"], result={
        "tool_name": call["name"], "call_id": call["id"], "success": True, "result": feedback,
    }, executed=True, pending=None)
    turn.load()
    assert turn.status()["questions"] == [
        {"question_id": request["question_id"], "sequence": pending["at"], "step": 0,
         "items": ["sections", "note"], "state": settle},
    ]
