"""Exercise owner review and the recorded conversation through the shipped CLI."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from wairu.sessions.coding_receipts import CodingReceipts, history_receipt
from wairu.sessions.journal import default_journal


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

    pending = asyncio.run(open_pending())
    _command([*args, "--commit", review["proposal"]], error="pending turn")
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
    assert _command([*extended_args, "--commit", extended["proposal"]])["sequence"] == 2
