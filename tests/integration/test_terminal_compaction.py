"""Verify manual compaction from the installed terminal across a restart."""

import json
import re
import sys
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_interactive_handoff import _closed_turn, conversation
from wairu.sessions.coding_handoff import CATEGORY, KIND, review_live_handoff
from wairu.sessions.journal import SessionJournal, default_journal

_CONTROL = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")


@pytest.mark.parametrize("recorded", [False, True], ids=["ordinary", "recorded"])
def test_compact_is_applied_after_reopen_without_rewriting_history(tmp_path, monkeypatch, recorded):
    pytest.importorskip("openai")
    if recorded:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = conversation()
    covering = None

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            texts = [row.get("content") for row in messages]
            assert covering in texts
            assert "Keep this recent question." in texts and "This answer settled." in texts
            assert not any(row.get("tool_call_id") == "reusable" or row.get("tool_calls") for row in messages)
            assert not any("larger log payload\n" * 60 in (text or "") for text in texts)
            assert "Check the compacted conversation." in texts
            return "CURRENT-COMPACT-REPLY"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        monkeypatch.setenv("HOME", env["HOME"])
        store = tmp_path / "sessions"
        store.mkdir()
        saved = store / "owner.json"
        saved.write_text(source.model_dump_json())
        original = saved.read_bytes()
        journal = default_journal()
        command = [
            str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
            "--provider", "deepseek", "--model", fixture.MODEL, "--session", "owner",
        ]
        if recorded:
            command.extend(("--record-turns", "--tui-backend", "avui"))
            _closed_turn(workspace, source.messages, provider="deepseek", model=fixture.MODEL)
        prompt = b"Enter sends" if recorded else b"wairu [owner]"

        with Peer(command, env, workspace, 55, tmp_path / "compact.log") as peer:
            peer.terminal(prompt)
            peer.send(b"/compact --preview --keep-recent 3\r")
            peer.terminal(b"Proposed handoff for")
            pattern = re.compile(rb"([0-9a-f]{64}) --keep-recent 3")
            while (proposal := pattern.search(_CONTROL.sub(b"", peer.buffer))) is None:
                peer.read("the exact handoff command")
            assert saved.read_bytes() == original and script.requests == []
            assert not journal.path.exists() or journal.streams(str(workspace), CATEGORY) == []
            if not recorded:
                peer.terminal(prompt)
                peer.send(b"/compact --keep-recent 3\r")
            else:
                peer.send(b"/compact --commit " + proposal.group() + b"\r")
            peer.terminal(b"Compacted 3 older messages")
            if not recorded:
                peer.terminal(prompt)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert saved.read_bytes() == original and script.requests == []
        [cut] = journal.streams(str(workspace), CATEGORY)
        [event] = journal.events(str(workspace), CATEGORY, cut["id"])
        assert event["kind"] == KIND
        body = event["body"]
        covering = body["text"]
        assert body["source_ids"] == ["constraint", "request", "result"]
        assert body["retained_messages"] == 3
        assert body["estimate"]["source_tokens"] > body["estimate"]["handoff_tokens"]
        assert "Do not run a deployment." in covering and "VERIFIED RESULT" in covering

        with Peer(command, env, workspace, 50, tmp_path / "reopened.log") as peer:
            peer.terminal(prompt)
            peer.send(b"Check the compacted conversation.\r")
            peer.terminal(b"CURRENT-COMPACT-REPLY")
            peer.terminal(b"turn 3" if recorded else prompt)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and len(script.requests) == 1
    history = json.loads(saved.read_text())["messages"]
    assert [row["id"] for row in history[:len(source.messages)]] == [row.id for row in source.messages]


async def test_local_proposal_cannot_commit_after_history_or_pending_work_changes(tmp_path):
    from llmcore.api import LLMCore

    from wairu.sessions.coding_receipts import CodingReceipts

    original = conversation()
    journal = SessionJournal(tmp_path / "journal")
    client = SimpleNamespace(
        chat=LLMCore.chat,
        chat_with_usage=LLMCore.chat_with_usage,
        get_runtime_config=lambda _: {"type": "json", "path": str(tmp_path / "sessions")},
        get_session=AsyncMock(return_value=original),
    )
    scope = (client, journal, str(tmp_path), "owner", "owner", 3)
    proposal = await review_live_handoff(*scope, None, recorded=False)
    assert not journal.path.exists()

    edited = original.model_copy(deep=True)
    edited.messages[-1].content = "A more recent verified answer"
    client.get_session.return_value = edited
    with pytest.raises(ValueError, match="Stale handoff preview"):
        await review_live_handoff(*scope, proposal["proposal"], recorded=False)
    assert not journal.path.exists()

    turn = CodingReceipts(journal, str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    client.get_session.return_value = original
    with pytest.raises(ValueError, match="pending turn"):
        await review_live_handoff(*scope, proposal["proposal"], recorded=False)
    assert not journal.streams(str(tmp_path), CATEGORY)
