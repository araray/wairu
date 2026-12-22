"""Verify manual compaction from the installed terminal across a restart."""

import json
import re
import sys
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.integration.test_interactive_handoff import _closed_turn, conversation
from wairu.sessions.coding_handoff import CATEGORY, KIND, REVIEW_CATEGORY, review_live_handoff
from wairu.sessions.journal import SessionJournal, contract_digest, default_journal

_CONTROL = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")


@pytest.mark.parametrize(("recorded", "text_only"), [
    (False, False), (True, False), (True, True),
], ids=["ordinary", "recorded", "recorded-text-only"])
def test_compact_is_applied_after_reopen_without_rewriting_history(tmp_path, monkeypatch, recorded, text_only):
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
    guidance = "Use the fixture workspace guidance."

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
            if text_only:
                assert body["stream"] is True and not body.get("tools")
                assert guidance in texts[-1] and texts[-1].endswith("Check the compacted conversation.")
            else:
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
            traces = tmp_path / "captures"
            traces.mkdir()
            command.extend(("--record-turns", "--tui-backend", "avui", "--trace-dir", str(traces), "--trace-context"))
            _closed_turn(workspace, source.messages, provider="deepseek", model=fixture.MODEL)
        if text_only:
            (workspace / "AGENTS.md").write_text(guidance)
            with (tmp_path / "wairu.toml").open("a") as profile:
                profile.write('\n[wairu.project]\nscoped_instructions=true\n[wairu.personas.advice]\ntool_allow=[]\n')
            command.extend(("--persona", "advice"))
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
            if recorded:
                peer.send(b"/compact --keep-recent 1\r")
                peer.terminal(b"Compacted 5 older messages")
                peer.send(b"/compact history\r")
                peer.terminal("Handoff #2 · latest".encode())
                peer.send(b"/compact show 1\r")
                peer.terminal(b"Source turn")
                peer.send(b"/compact restore 1\r")
                peer.terminal(b"Restored handoff #1 as #3")
                peer.send(b"/compact restore 1\r")
                peer.terminal(b"Handoff #3 already uses the selected extract")
            else:
                peer.terminal(prompt)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert saved.read_bytes() == original and script.requests == []
        [cut] = journal.streams(str(workspace), CATEGORY)
        event, *later = journal.events(str(workspace), CATEGORY, cut["id"])
        assert event["kind"] == KIND
        body = event["body"]
        covering = body["text"]
        assert body["source_ids"] == ["constraint", "request", "result"]
        assert body["retained_messages"] == 3
        assert body["estimate"]["source_tokens"] > body["estimate"]["handoff_tokens"]
        assert "Do not run a deployment." in covering and "VERIFIED RESULT" in covering
        if recorded:
            extended, restored = [item["body"] for item in later]
            assert len(extended["source_ids"]) == 5
            assert restored["text"] == covering and restored["source_ids"] == body["source_ids"]
            assert restored["restored_from"] == {"sequence": 1, "proposal": contract_digest(body)}
            assert restored["superseded"] == {"sequence": 2, "proposal": contract_digest(extended)}
        else:
            assert not later

        with Peer(command, env, workspace, 50, tmp_path / "reopened.log") as peer:
            peer.terminal(prompt)
            if recorded:
                peer.send(b"/compact audit 3 --against 2\r")
                peer.terminal(b"Compaction source audit")
                peer.terminal(b"0 newly covered")
                peer.terminal(b"2 released")
                peer.terminal(b"Outside cut")
            else:
                peer.send(b"/compact audit --from 4 --limit 1 --text\r")
                peer.terminal(b"Compaction source audit")
                peer.terminal(b"Message #4")
                peer.terminal(b"VERIFIED RESULT")
                peer.terminal(prompt)
            assert script.requests == [] and saved.read_bytes() == original
            peer.send(b"Check the compacted conversation.\r")
            peer.terminal(b"CURRENT-COMPACT-REPLY")
            peer.terminal(b"turn 3" if recorded else prompt)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        if recorded:
            from wairu.sessions.trace import inspect_trace
            from wairu.sessions.trace_ancestry import inspect_ancestry

            [capture] = traces.glob("*.jsonl")
            ancestry = inspect_ancestry(inspect_trace(capture, include_context=True), "1")
            assert ancestry["state"] == "matched_at_adapter_input" and ancestry["history_coverage"] == "complete"
            assert [cut["sequence"] for cut in ancestry["cuts"]] == [3]

    assert not script.failures and len(script.requests) == 1
    history = json.loads(saved.read_text())["messages"]
    assert [row["id"] for row in history[:len(source.messages)]] == [row.id for row in source.messages]
    if text_only:
        assert history[-2]["content"] == "Check the compacted conversation."
        assert history[-1]["content"] == "CURRENT-COMPACT-REPLY"


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_recorded_auto_compacts_lite_history_across_both_terminals(tmp_path, monkeypatch, launcher):
    pytest.importorskip("avui")
    from tests.integration.test_repl_route_picker import Script

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = conversation()
    prompt = "Analyze the workspace and create a comprehensive report with recommendations."
    prior = "The Darwin review kept the warehouse constraint."
    later = "The second Darwin review confirmed the access boundary."
    answer = "COMPACTED-AUTO-REPLY"
    entered, release = Event(), Event()
    queued, finish_queue = Event(), Event()
    phase, covering = "darwin", None
    provider = Script()

    def hold(started, settled):
        def reply():
            started.set()
            assert settled.wait(30)
            return "1. Report the saved constraints."

        return reply

    def respond(body):
        messages = body["messages"]
        text = json.dumps(messages)
        if phase == "lite":
            assert covering and covering in [row.get("content") for row in messages]
            assert prior in text and "larger log payload\\n" * 60 not in text
            assert not any(row.get("tool_call_id") == "reusable" or row.get("tool_calls") for row in messages)
            return answer
        if "strategic planning agent" in text:
            if phase == "darwin" and not entered.is_set():
                return hold(entered, release)
            if phase == "queued" and not queued.is_set():
                return hold(queued, finish_queue)
            return "1. Report the saved constraints."
        return f"Final Answer: {prior if phase == 'darwin' else later}"

    provider.answer = respond
    with fixture.serve(provider) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        config = tmp_path / "wairu.toml"
        with config.open("a") as profile:
            profile.write("\n[wairu.interactive]\nnext_motion=false\n")
        store = tmp_path / "sessions"
        store.mkdir()
        saved = store / "owner.json"
        saved.write_text(source.model_dump_json())
        original = saved.read_bytes()
        journal = default_journal()
        lite_source = _closed_turn(workspace, source.messages, provider="deepseek", model=fixture.MODEL)
        scope = str(workspace), CATEGORY
        flags = ["--config", str(config), "run", "--engine", "auto", "--record-turns", "--session", "owner",
                 "--provider", "deepseek", "--model", fixture.MODEL]
        other = "wairu-next" if launcher == "wairu" else "wairu"
        ready = {"wairu": b"wairu [owner]>", "wairu-next": b"Enter sends"}

        def terminal(name, log):
            command = [str(Path(sys.executable).with_name(name)), *flags]
            if name == "wairu":
                command.append("--no-tui")
            return Peer(command, env, workspace, 70, tmp_path / f"{log}.log", dimensions=(24, 80))

        try:
            with terminal(launcher, "interrupted") as peer:
                peer.terminal(ready[launcher])
                peer.send(f"{prompt}\r".encode())
                assert entered.wait(25)
                peer.kill()
        finally:
            release.set()

        with terminal(other, "compact") as peer:
            peer.terminal(ready[other])
            peer.send(b"/compact --keep-recent 3\r")
            peer.terminal(b"Settle or archive the pending turn")
            assert len(provider.requests) == 1 and not journal.streams(*scope)
            peer.send(b"/resume-turn --retry-provider-at 1\r")
            peer.terminal(prior.encode())
            if other == "wairu-next":
                phase = "queued"
                peer.send(b"Analyze the new requirements and create a comprehensive report with recommendations.\r")
                try:
                    assert queued.wait(25)
                    peer.send(b"/compact --preview --keep-recent 3")
                    peer.send(b"\x1bv")
                    peer.terminal(b"FAROL")
                    peer.send(b"\r")
                    peer.terminal(b"Compaction queued for the end of this turn.")
                    assert not journal.streams(*scope)
                finally:
                    finish_queue.set()
                peer.terminal(later.encode())
            else:
                peer.send(b"/compact --preview --keep-recent 3\r")
            pattern = re.compile(rb"([0-9a-f]{64})\s+--keep-recent\s+3")
            while (proposal := pattern.search(_CONTROL.sub(b"", peer.buffer))) is None:
                peer.read("the exact Lite handoff command")
            calls = len(provider.requests)
            assert not journal.streams(*scope) and saved.read_bytes() == original
            peer.send(b"/compact --commit " + proposal.group(1) + b" --keep-recent 3\r")
            peer.terminal(b"Compacted 3 older messages")
            peer.send(b"/compact --keep-recent 1\r")
            peer.terminal(b"Compacted 5 older messages")
            peer.send(b"/compact restore 1\r")
            peer.terminal(b"Restored handoff #1 as #3")
            assert len(provider.requests) == calls and saved.read_bytes() == original
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        [stream] = journal.streams(*scope)
        first, extended, restored = [row["body"] for row in journal.events(*scope, stream["id"])]
        covering = restored["text"]
        assert first["source_turn"] == lite_source.id and covering == first["text"] and prior not in covering
        assert restored["restored_from"] == {"sequence": 1, "proposal": contract_digest(first)}
        assert restored["superseded"] == {"sequence": 2, "proposal": contract_digest(extended)}

        with terminal(launcher, "reopened") as peer:
            peer.terminal(ready[launcher])
            peer.send(b"/compact audit 3 --against 2 --limit 2\r")
            peer.terminal(b"Compaction source audit")
            peer.terminal(b"2 released")
            phase = "lite"
            peer.send(b"Check the compacted conversation.\r")
            peer.terminal(answer.encode())
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
        assert not provider.failures and len(provider.requests) == calls + 1
        history = json.loads(saved.read_text())["messages"]
        assert [row["id"] for row in history[:len(source.messages)]] == [row.id for row in source.messages]


@pytest.mark.parametrize(("recorded", "automatic", "focused"), [
    (False, False, False), (True, False, False), (True, True, False),
    (True, False, True), (True, True, True),
], ids=["ordinary", "recorded", "already-compacted", "focused", "already-compacted-focused"])
def test_avui_compact_queues_behind_a_native_tool_turn(tmp_path, monkeypatch, recorded, automatic, focused):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("QUEUE-FIXTURE-EVIDENCE\n")
    entered, release = Event(), Event()
    source = conversation()
    focus = "Keep the verifier's result from the covered exchange."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                def first_reply():
                    entered.set()
                    if not release.wait(30):
                        raise ValueError("The operator did not queue compaction")
                    return "queue-read", "read_file_lines", {"path": "evidence.txt"}

                return first_reply
            if len(self.requests) == 3 and focused:
                payload = body["messages"][-1]["content"]
                if json.loads(payload.splitlines()[-1]) != {"focus": focus} or "VERIFIED RESULT" not in payload:
                    raise ValueError("The focused summary lost the requested evidence")
                return json.dumps({"entries": [{
                    "kind": "verification", "text": "The saved verifier reported completion.",
                    "citations": [{"source": "result", "quote": "VERIFIED RESULT"}],
                }]})
            feedback = fixture.native_feedback(body["messages"], "queue-read")
            if len(self.requests) != 2 or "QUEUE-FIXTURE-EVIDENCE" not in json.dumps(feedback):
                raise ValueError("The native tool result was not delivered")
            return "QUEUE-FIXTURE-DONE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        config = tmp_path / "wairu.toml"
        if automatic or focused:
            with config.open("a") as stream:
                stream.write('\n[wairu.compaction]\n')
                if automatic:
                    stream.write('auto="literal"\nthreshold=0.009\nkeep_recent=3\n')
                if focused:
                    stream.write(f'summary_route="deepseek:{fixture.MODEL}"\n')
        store = tmp_path / "sessions"
        store.mkdir()
        (store / "owner.json").write_text(source.model_dump_json())
        journal = default_journal()
        scope = str(workspace), CATEGORY
        command = [
            str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--session", "owner", "--tui-backend", "avui",
        ]
        previous = None
        if recorded:
            command.append("--record-turns")
            previous = _closed_turn(workspace, source.messages, provider="deepseek", model=fixture.MODEL)
        with Peer(command, env, workspace, 55, tmp_path / "queued.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Read the evidence file.\r")
            try:
                assert entered.wait(20)
                peer.send(b"/compact history\r")
                peer.terminal(("Handoff #1 · latest" if automatic else "No committed handoffs").encode())
                if automatic:
                    peer.send(b"/compact audit\r")
                    peer.terminal(b"Compaction source audit")
                    peer.terminal(b"Message #4")
                selection = f' --focus "{focus}"' if focused else ""
                peer.send(f"/compact --keep-recent 3{selection}\r".encode())
                peer.visible("Compaction queued for the end of this turn.")
                assert len(script.requests) == 1
                assert (journal.path.exists() and bool(journal.streams(*scope))) is automatic
            finally:
                release.set()
            peer.terminal(b"QUEUE-FIXTURE-DONE")
            if focused and not automatic:
                peer.terminal(b"Proposed handoff for")
                [draft] = journal.streams(str(workspace), REVIEW_CATEGORY)
                events = journal.events(str(workspace), REVIEW_CATEGORY, draft["id"])
                assert [event["kind"] for event in events] == [
                    "summary.started", "summary.finished", "context.proposed",
                ]
                proposed = events[-1]
                assert proposed["body"]["summary"]["projection"] == "model" and not journal.streams(*scope)
                proposal = contract_digest(proposed["body"])
                peer.send(f"/compact --commit {proposal} --keep-recent 3\r".encode())
                peer.terminal(b"Compacted ")
            else:
                peer.terminal(b"already compacted" if automatic else b"Compacted ")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and len(script.requests) == (3 if focused and not automatic else 2)
    [cut] = journal.streams(*scope)
    [event] = journal.events(*scope, cut["id"])
    assert event["kind"] == KIND and ("automatic" in event["body"]) is automatic
    source_turn = event["body"]["source_turn"]
    assert (source_turn is not None) is recorded
    if recorded:
        assert (source_turn == previous.id) is automatic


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


@pytest.mark.parametrize("engine", ["lite", "darwin"])
async def test_restore_requires_the_original_source_and_an_idle_conversation(tmp_path, engine):
    from llmcore.api import LLMCore

    from wairu.sessions.coding_handoff import handoff_stream
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.compaction_history import audit_compactions, restore_compaction

    original = conversation()
    original.messages[1].content += " A\u2028B."
    journal = SessionJournal(tmp_path / "journal")
    client = SimpleNamespace(
        chat=LLMCore.chat,
        chat_with_usage=LLMCore.chat_with_usage,
        get_runtime_config=lambda _: {"type": "json", "path": str(tmp_path / "sessions")},
        get_session=AsyncMock(return_value=original),
    )
    scope = (client, journal, str(tmp_path), "owner", "owner")
    for keep_recent in (3, 1):
        draft = await review_live_handoff(*scope, keep_recent, None, recorded=False)
        await review_live_handoff(*scope, keep_recent, draft["proposal"], recorded=False)

    altered = original.model_copy(deep=True)
    altered.messages[1].content = "Changed covered text"
    client.get_session.return_value = altered
    with pytest.raises(ValueError, match="no longer matches its saved source messages"):
        await audit_compactions(*scope, sequence=2, against=1)
    with pytest.raises(ValueError, match="source no longer matches"):
        await restore_compaction(*scope, 1)

    client.get_session.return_value = original
    comparison = await audit_compactions(*scope, sequence=2, against=1, limit=1, show_text=True)
    assert "2 newly covered · 0 released" in comparison
    assert "Message #5 · assistant · Outside cut → Excerpt" in comparison
    assert "/compact audit 2 --against 1 --from 6 --limit 1 --text" in comparison
    assert "larger log payload" not in comparison
    first = await audit_compactions(*scope, sequence=1, limit=1, show_text=True)
    assert "Message #2 · user · Full text" in first and r"A\u2028B" in first
    assert "/compact audit 1 --from 3 --limit 1 --text" in first
    with pytest.raises(ValueError, match="No committed handoff"):
        await restore_compaction(*scope[:3], "other", "owner", 1)

    async def load_while_turn_opens(_session_id):
        if engine == "darwin":
            from wairu.sessions.darwin_recording import (
                INTERACTIVE_DARWIN_RECORDING,
                DarwinRecording,
            )
            from wairu.sessions.fly_checkpoint import FlyDarwinRoute
            from wairu.sessions.journal import JournalWriter

            writer = JournalWriter(journal, str(tmp_path), "owner", INTERACTIVE_DARWIN_RECORDING)
            await DarwinRecording(writer).open({"prompt": "Inspect the current project."},
                                               FlyDarwinRoute("fixture", "model", "0" * 64), None)
        else:
            pending = CodingReceipts(journal, str(tmp_path), parent="owner")
            await pending.open_interactive(llmcore_session_id="owner")
        return original

    # Open the competing turn after the initial idle check but before publication.
    client.get_session.reset_mock()
    client.get_session.side_effect = load_while_turn_opens
    with pytest.raises(ValueError, match="pending turn"):
        await restore_compaction(*scope, 1)
    client.get_session.assert_awaited_once_with("owner")
    with pytest.raises(ValueError, match="pending turn"):
        await restore_compaction(*scope, 1)
    client.get_session.assert_awaited_once_with("owner")
    stream = handoff_stream(str(tmp_path), "owner", "owner")
    assert len(journal.events(str(tmp_path), CATEGORY, stream)) == 2
