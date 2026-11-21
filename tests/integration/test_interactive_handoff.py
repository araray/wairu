"""Exercise owner review and the recorded conversation through the shipped CLI."""

import asyncio
import json
import multiprocessing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from tests.integration.test_coding_recovery import install_coding_provider
from tests.integration.test_coding_recovery import workspace as coding_workspace
from tests.integration.test_interactive_coding import _eventually, _stop
from wairu.sessions.coding_receipts import CodingReceipts, history_receipt
from wairu.sessions.journal import default_journal

workspace = coding_workspace


def conversation():
    from llmcore.models import ChatSession, Message

    return ChatSession(id="owner", messages=[
        Message(id="system", role="system", content="Workspace rules."),
        Message(id="constraint", role="user", content="Keep the verified behavior. 🧪\nDo not run a deployment."),
        Message(id="request", role="assistant", content="", tool_calls=[{
            "id": "reusable", "type": "function", "function": {"name": "run_command", "arguments": "{}"},
        }]),
        Message(
            id="result", role="tool", tool_call_id="reusable",
            content="VERIFIER START\n" + "larger log payload\n" * 2500 + "VERIFIED RESULT",
        ),
        Message(id="older", role="assistant", content="The verification finished.\n" + "Details. " * 250),
        Message(id="recent", role="user", content="Keep this recent question."),
        Message(id="answer", role="assistant", content="This answer settled."),
    ])


def _closed_turn(root, messages):
    async def record():
        turn = CodingReceipts(default_journal(), str(root), parent="owner")
        await turn.open_interactive(
            llmcore_session_id="owner", provider="fixture", model="fixture-model",
            history=history_receipt(messages[:1]),
            archive_history_digest=history_receipt(messages[:1], exclude_tokens=True)["digest"],
        )
        await turn.add("attempt.settled", "0", step=0, text=messages[-1].content, calls=[])
        await turn.add("turn.closed", "", response=messages[-1].content, session_id="owner")
        return turn

    return asyncio.run(record())


def _command(args, *, error=None):
    from wairu.cli.main import app

    result = CliRunner().invoke(app, args)
    if error:
        assert result.exit_code == 2 and error in result.output, (result.output, result.exception)
        return
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def test_handoff_command_needs_current_owner_review_and_extends_the_cut(tmp_path, monkeypatch):
    from llmcore.api import LLMCore

    from wairu.sessions.coding_handoff import CATEGORY, KIND, supports_handoff

    if not supports_handoff(LLMCore):
        pytest.skip("installed llmcore predates verified handoffs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    source = conversation()
    client = SimpleNamespace(
        chat=LLMCore.chat, chat_with_usage=LLMCore.chat_with_usage,
        get_session=AsyncMock(return_value=source), close=AsyncMock(),
        get_runtime_config=lambda _: {"type": "json", "path": str(tmp_path / "sessions")},
    )
    monkeypatch.setattr(LLMCore, "create", AsyncMock(return_value=client))
    turn = _closed_turn(tmp_path, source.messages)
    base = ["turn", "handoff", turn.id, "--session", "owner"]
    args = [*base, "--keep-recent", "3"]
    _command(["turn", "handoff", turn.id, "--session", "different"], error="named parent")
    review = _command(args)
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    assert review["source_ids"] == ["constraint", "request", "result"]
    assert review["retained_messages"] == 3
    assert review["estimate"]["source_tokens"] > review["estimate"]["handoff_tokens"]
    [constraint, request, result] = map(json.loads, review["text"].splitlines()[2:])
    assert constraint["text"] == source.messages[1].content
    assert request["source"] == "request"
    assert result["head"].startswith("VERIFIER START") and result["tail"].endswith("VERIFIED RESULT")
    assert result["omitted_chars"] > 40000

    source.messages[2].content = "Updated saved source."
    _command([*args, "--commit", review["proposal"]], error="Stale handoff preview")
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    source.messages[2].content = ""

    async def open_pending():
        pending = CodingReceipts(turn.journal, turn.workspace, parent=turn.parent)
        await pending.open_interactive(llmcore_session_id="owner")
        return pending

    async def open_while_loading(_):
        nonlocal pending
        pending = await open_pending()
        return source

    pending = None
    client.get_session.side_effect = open_while_loading
    _command([*args, "--commit", review["proposal"]], error="pending turn")
    client.get_session.side_effect = None
    assert pending is not None and turn.journal.streams(turn.workspace, CATEGORY) == []
    asyncio.run(pending.add("turn.closed", "", session_id="owner"))
    _command([*args, "--commit", review["proposal"]], error="latest closed turn")

    turn = _closed_turn(tmp_path, source.messages)
    base[2] = turn.id
    args = [*base, "--keep-recent", "3"]
    review = _command(args)
    accepted = _command([*args, "--commit", review["proposal"]])
    assert accepted == {"sequence": 1, **review}
    assert accepted == _command([*args, "--commit", review["proposal"]])
    stream, = turn.journal.streams(turn.workspace, CATEGORY)
    [event] = list(turn.journal.replay(turn.workspace, CATEGORY, stream["id"]))
    assert event["kind"] == KIND and event["body"]["text"] == review["text"]

    _command(args, error="must extend")
    extended_args = [*base, "--keep-recent", "1"]
    extended = _command(extended_args)
    assert extended["previous"] == review["proposal"] and extended["previous_sequence"] == 1
    assert extended["source_ids"] == [*review["source_ids"], "older", "recent"]
    configured_store = client.get_runtime_config
    client.get_runtime_config = lambda _: {"type": "json", "path": str(tmp_path / "other-store")}
    _command([*extended_args, "--commit", extended["proposal"]], error="previous handoff belongs")
    client.get_runtime_config = configured_store
    assert _command([*extended_args, "--commit", extended["proposal"]])["sequence"] == 2


def _interactive_host(root, command, prompt, cut, reached, output):
    from wairu.cli.main import app
    from wairu.repl import session
    from wairu.sessions.tool_dispatch import ToolDispatcher

    provider = install_coding_provider(root, None, reached)
    original = ToolDispatcher.run_turn

    if cut == "admitted":
        async def run_turn(self, *args, receipts=None, **kwargs):
            assert receipts and receipts.opened["history_handoff"]["sequence"] == 1
            reached.set()
            await asyncio.Event().wait()
            return await original(self, *args, receipts=receipts, **kwargs)

        ToolDispatcher.run_turn = run_turn

    if cut == "feedback":
        original_chat = ToolDispatcher._chat_recorded

        async def chat_recorded(self, receipts, step, *args, **kwargs):
            if step == 1:
                assert receipts.inflight is None
                assert receipts.results["0/reusable"]["executed"]
                reached.set()
                await asyncio.Event().wait()
            return await original_chat(self, receipts, step, *args, **kwargs)

        ToolDispatcher._chat_recorded = chat_recorded

    async def response(*, context, **kwargs):
        with (root / "normalized.jsonl").open("a") as stream:
            stream.write(json.dumps([
                message.model_dump(mode="json", exclude={"tokens"}) for message in context
            ]) + "\n")
        feedback = [message for message in context if message.role == "tool"]
        if feedback:
            assert feedback[-1].tool_call_id == "reusable"
            assert "value = 1" in feedback[-1].content
            return {"message": {"role": "assistant", "content": "Verified across the handoff."}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": "reusable", "type": "function", "function": {
                "name": "read_file_lines", "arguments": '{"path":"answer.py"}',
            },
        }]}}

    provider.chat_completion.side_effect = response

    if cut == "legacy":
        from llmcore.api import LLMCore

        async def legacy_chat(*args, **kwargs):
            raise AssertionError("An unsupported producer must stop before chat")

        LLMCore.chat = legacy_chat

    if cut == "narrow":
        from llmcore.memory.manager import MemoryManager

        async def window(*args):
            return 64

        MemoryManager._get_precise_context_length = window

    class Prompt:
        def __init__(self, **kwargs):
            self.prompts = iter((prompt, "/quit") if prompt else ("/quit",))

        async def prompt_async(self, label):
            return next(self.prompts)

    session.PromptSession = Prompt
    result = CliRunner().invoke(app, ["--config", "fixture.toml", *command])
    output.put((result.exit_code, result.output, repr(result.exception)))


def _start(root, command, *, prompt=None, cut=None):
    context = multiprocessing.get_context("spawn")
    reached, output = context.Event(), context.Queue()
    process = context.Process(target=_interactive_host, args=(root, command, prompt, cut, reached, output))
    process.start()
    return process, reached, output


def _complete(root, command, *, cut=None):
    process, _, output = _start(root, command, cut=cut)
    try:
        code, text, exception = output.get(timeout=50)
        assert code == 0, (text, exception)
        return text
    finally:
        _stop(process, output)


def test_admitted_handoff_replays_after_process_death_and_fences_a_changed_source(workspace, monkeypatch):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import supports_handoff

    if not supports_handoff(LLMCore):
        pytest.skip("installed llmcore predates verified handoffs")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    source = conversation()
    earlier = [
        message
        for index in range(40)
        for message in (
            Message(id=f"question-{index}", role="user", content=f"Review case {index}."),
            Message(id=f"answer-{index}", role="assistant", content="Reviewed. " + "Evidence details. " * 60),
        )
    ]
    source.messages[-2:-2] = earlier
    source.messages.insert(-2, Message(
        id="attachment", role="user", content="See the diagram.",
        metadata={"inline_images": [{"url": "https://fixture.invalid/diagram.png"}]},
    ))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, message in enumerate(source.messages):
        message.timestamp = start + timedelta(seconds=index)
    (workspace / "sessions").mkdir()
    path = workspace / "sessions/owner.json"
    path.write_text(source.model_dump_json())
    closed = _closed_turn(workspace, source.messages)
    review_args = ["turn", "handoff", closed.id, "--session", "owner", "--keep-recent", "2"]
    preview = json.loads(_complete(workspace, review_args))
    committed = json.loads(_complete(workspace, [*review_args, "--commit", preview["proposal"]]))
    assert committed["source_ids"] == ["constraint", "request", "result", "older", *(m.id for m in earlier)]
    assert committed["retained_messages"] == 3

    profile = ["run", "--engine", "lite", "--no-tui"]
    process, reached, output = _start(
        workspace, [*profile, "--record-turns", "--session", "owner"],
        prompt="Read and verify the current file.", cut="admitted",
    )
    try:
        _eventually(process, output, reached.is_set)
    finally:
        _stop(process, output)
    head, _ = closed.journal.streams(closed.workspace, "coding")
    pinned = _command(["turn", "show", head["id"]])["history_handoff"]
    assert pinned == {"sequence": 1, "proposal": preview["proposal"]}
    assert not (workspace / "normalized.jsonl").exists()

    resume = [*profile, "--resume-turn", head["id"]]
    assert "handoff_unavailable" in _complete(workspace, resume, cut="legacy")
    assert not (workspace / "normalized.jsonl").exists()
    changed = source.model_copy(deep=True)
    changed.messages[3].content = "Tampered source"
    path.write_text(changed.model_dump_json())
    assert "handoff_changed" in _complete(workspace, resume)
    assert not (workspace / "normalized.jsonl").exists()
    events = _command(["turn", "show", head["id"], "--events"])
    assert [event["kind"] for event in events] == ["turn.opened", "recovery.blocked", "recovery.blocked"]

    path.write_text(source.model_dump_json())
    assert "context_handoff_overflow" in _complete(workspace, resume, cut="narrow")
    status = _command(["turn", "show", head["id"]])
    assert status["last_context_preflight"]["context_source"] == "history_handoff"
    assert status["unsettled_model_step"] is None
    assert not (workspace / "normalized.jsonl").exists()

    process, reached, output = _start(workspace, resume, cut="feedback")
    try:
        _eventually(process, output, reached.is_set)
    finally:
        _stop(process, output)
    status = _command(["turn", "show", head["id"]])
    assert status["calls"] == [{"id": "reusable", "name": "read_file_lines", "state": "settled", "step": 0}]
    assert status["unsettled_model_step"] is None

    assert "Verified across the handoff." in _complete(workspace, resume)
    initial, follow_up = [
        json.loads(raw) for raw in (workspace / "normalized.jsonl").read_text().splitlines()
    ]
    for message_list in (initial, follow_up):
        matching = [m for m in message_list if m["content"] == preview["text"]]
        assert len(matching) == 1 and matching[0]["role"] == "assistant"
        assert not set(committed["source_ids"]).intersection(m["id"] for m in message_list)
        attachment = next(m for m in message_list if m["id"] == "attachment")
        assert attachment["metadata"] == source.messages[-3].metadata
    assert [m["tool_call_id"] for m in follow_up if m["role"] == "tool"] == ["reusable"]
    persisted = ChatSession.model_validate_json(path.read_text())
    assert persisted.messages[:len(source.messages)] == source.messages
    assert all(message.content != preview["text"] for message in persisted.messages)
    events = _command(["turn", "show", head["id"], "--events"])
    assert sum(event["kind"] == "tool.result" for event in events) == 1
