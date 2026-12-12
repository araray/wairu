"""Exercise /btw through the installed terminal and native provider feedback."""

import asyncio
import json
import sys
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.usage import UsageTally


def test_side_snapshot_replays_only_completed_exchanges():
    from wairu.repl.side_chat import _completed_history

    transcript = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Unanswered draft"},
        {"role": "user", "content": "Failed question"},
        {"role": "assistant", "content": "Provider diagnostic", "kind": "diagnostic"},
        {"role": "user", "content": "Orphan prompt", "turn_id": "old"},
        {"role": "assistant", "content": "Unrelated reply", "turn_id": "different"},
        {"role": "user", "content": "Latest question", "turn_id": "latest"},
        {"role": "user", "content": "Unrelated steering", "kind": "steering", "turn_id": "old"},
        {"role": "user", "content": "Delivered steering", "kind": "steering", "turn_id": "latest"},
        {"role": "assistant", "content": "Tool narration", "kind": "tool_text", "turn_id": "latest"},
        {"role": "assistant", "content": "Latest answer", "turn_id": "latest"},
        {"role": "user", "content": "Waiting for approval"},
    ]
    assert _completed_history(transcript) == [
        ("user", "Earlier question"), ("assistant", "Earlier answer"),
        ("user", "Latest question"), ("user", "Delivered steering"), ("assistant", "Latest answer"),
    ]


async def test_side_reader_scope_intersects_the_parent_persona_and_workspace(tmp_path):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.repl.side_chat import _workspace_readers
    from wairu.sessions.tool_dispatch import ToolDispatcher

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE-THE-CHECKOUT")
    (workspace / "inside.txt").write_text("IN-THE-CHECKOUT")
    source = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await source.initialize()
    dispatcher = ToolDispatcher(None, "parent", tools=source.get_tools(), tool_allow={"glob", "read_file_lines", "edit_file"})
    tools = {tool.name: tool for tool in _workspace_readers(dispatcher, workspace)}
    assert set(tools) == {"glob", "read_file_lines"}
    reader = tools["read_file_lines"].handler
    assert "IN-THE-CHECKOUT" in json.dumps(await reader(str(workspace / "inside.txt")))
    assert "OUTSIDE-THE-CHECKOUT" not in json.dumps(await reader(str(outside)))
    assert source.allowed_dirs == [str(tmp_path)]


async def test_cancelled_side_question_keeps_settled_usage_and_discards_transient_state(monkeypatch):
    from wairu.repl import side_chat
    from wairu.repl.session import REPLSession
    from wairu.sessions.correlation import correlation_scope, current_correlation_id

    entered = asyncio.Event()
    discarded = []

    class Dispatcher:
        def __init__(self, _client, identity, **_options):
            self.session_id = identity
            self.usage_tally = UsageTally()

        async def run_turn(self, *_args, **_options):
            assert current_correlation_id() == self.session_id
            self.usage_tally.record_call(17, 3)
            entered.set()
            await asyncio.Future()

    owner = REPLSession(enable_tui=False)
    owner._llmcore = SimpleNamespace(discard_transient_state=discarded.append)
    monkeypatch.setattr(owner, "_require_grimoire_runtime", lambda: SimpleNamespace(
        render_system=lambda _name: "side system", render=lambda _name: "continuation",
    ))
    monkeypatch.setattr(side_chat, "ToolDispatcher", Dispatcher)
    monkeypatch.setattr(side_chat.SideConversation, "_route", lambda _self, _identity: ({}, {}))
    side = side_chat.SideConversation(owner)
    with correlation_scope("main-turn"):
        request = asyncio.create_task(side.ask("Will this be cancelled?"))
        async with asyncio.timeout(5):
            await entered.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert current_correlation_id() == "main-turn"
    [identity] = discarded
    assert identity.startswith("btw-")
    assert owner._side_usage.calls == 1 and owner._side_usage.total_tokens == 20
    assert not side.history


async def test_side_question_deadline_covers_route_preparation(monkeypatch):
    from wairu.repl import side_chat
    from wairu.repl.session import REPLSession

    release = Event()
    owner = REPLSession(enable_tui=False)
    owner._config = {"wairu": {"side_chat": {"timeout_seconds": 0.05, "max_tool_rounds": 0}}}
    owner._llmcore = SimpleNamespace(discard_transient_state=lambda _identity: None)
    monkeypatch.setattr(owner, "_require_grimoire_runtime", lambda: SimpleNamespace(
        render_system=lambda _name: "side system", render=lambda _name: "continuation",
    ))

    def prepare(*_args):
        release.wait(2)
        return {}, {}

    def unexpected_scope(*_args):
        pytest.fail("Text-only side chat must skip workspace tool preparation")

    monkeypatch.setattr(side_chat.SideConversation, "_route", prepare)
    monkeypatch.setattr(side_chat, "_workspace_readers", unexpected_scope)
    try:
        with pytest.raises(TimeoutError):
            await side_chat.SideConversation(owner).ask("Can the route prepare in time?")
    finally:
        release.set()
    assert owner._side_usage.calls == 0


@pytest.mark.parametrize("profile", ["direct", "budgeted", "pool"])
def test_side_chat_uses_settled_context_and_keeps_the_main_approval(tmp_path, monkeypatch, profile):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    replay_marker = "FIXTURE-REPLAY-METADATA"
    completion = fixture.completion

    def with_replay(body, answer):
        mime, payload = completion(body, answer)
        if isinstance(answer, tuple) and answer[0].startswith("side-"):
            response = json.loads(payload)
            response["choices"][0]["message"]["reasoning_content"] = replay_marker
            payload = json.dumps(response)
        return mime, payload

    monkeypatch.setattr(fixture, "completion", with_replay)

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "concept.txt").write_text("SIDE-FILE-EVIDENCE\n")
    (workspace / "quote.py").write_text(fixture.ORIGINAL)
    question = "What was the label, and what is in concept.txt?"
    followup = "Repeat the side evidence."
    initial = "Remember the north label."
    primary = "Apply the test edit to quote.py."
    followup_started, release_followup = Event(), Event()

    def finish_followup():
        followup_started.set()
        assert release_followup.wait(12)
        return "SIDE-FOLLOWUP-COMPLETE"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.side_steps = 0

        def answer(self, body):
            messages = body["messages"]
            text = json.dumps(messages)
            last = messages[-1]["content"]
            if "latest side question" in messages[0].get("content", ""):
                assert initial in text and "NORTH-LABEL-BLUE" in text
                assert primary not in text and "main-edit" not in text
                self.side_steps += 1
                tools = {row["function"]["name"] for row in body.get("tools", [])}
                assert tools <= {"list_dir", "glob", "grep", "read_file_lines"}
                if last == question:
                    assert "glob" in tools
                    return "side-call", "glob", {"pattern": "concept.txt"}
                if last == followup:
                    assert question in text and "SIDE-ANSWER-COMPLETE" in text
                    return finish_followup
                if self.side_steps == 2:
                    result = fixture.native_feedback(messages, "side-call")
                    assert result[0] == ("call", "glob")
                    assert "concept.txt" in json.dumps(result) and result[1][2] is False
                    assert any(row.get("reasoning_content") == replay_marker for row in messages)
                    assert "read_file_lines" in tools
                    return "side-call", "read_file_lines", {"path": "concept.txt"}
                result = fixture.native_feedback(messages, "side-call")
                assert result[0] == ("call", "read_file_lines")
                assert "SIDE-FILE-EVIDENCE" in json.dumps(result) and result[1][2] is False
                assert any(row.get("reasoning_content") == replay_marker for row in messages)
                return "SIDE-ANSWER-COMPLETE"
            assert question not in text and followup not in text and "SIDE-FILE-EVIDENCE" not in text
            if last == initial:
                return "NORTH-LABEL-BLUE"
            if last == primary:
                return "main-edit", *fixture.tool_steps("wairu")[1]
            result = fixture.native_feedback(messages, "main-edit")
            assert result[0] == ("call", "edit_file") and result[1][2] is False
            return "MAIN-EDIT-SETTLED"

    script = Script()
    guarded = profile != "direct"
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        prefix = ["--config", str(tmp_path / "wairu.toml")]
        command = [str(entry), *prefix, "run", "--engine", "lite", "--record-turns", "--session", "owner",
                   "--tui-backend", "avui"]
        if profile == "pool":
            with (tmp_path / "wairu.toml").open("a") as config:
                config.write(f'\n[routing.pools.review]\nstrategy="priority"\ntargets=["deepseek:{fixture.MODEL}"]\n')
            command += ["--pool", "review"]
        else:
            command += ["--provider", "deepseek", "--model", fixture.MODEL]
        if guarded:
            code, expired, output, error = fixture.invoke(
                entry, [*prefix, "budget", "create", "--usd", "1", "--max-output-tokens", "768"], env, workspace, 25,
            )
            assert code == 0 and not expired, error.decode(errors="replace")
            budget = json.loads(output)["budget_id"]
            command += ["--budget", budget]
        transcript = tmp_path / "btw.log"
        with Peer(command, env, workspace, 65, transcript, screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(initial.encode() + b"\r")
            peer.terminal(b"NORTH-LABEL-BLUE")
            peer.terminal(b"turn 1")
            peer.send(primary.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/btw\r")
            peer.terminal(b"Enter a side question")
            assert len(script.requests) == 2
            peer.send(question.encode() + b"\r")
            peer.terminal(b"SIDE-ANSWER-COMPLETE")
            peer.terminal(b"Enter a follow-up")
            peer.send(followup.encode() + b"\r")
            try:
                assert followup_started.wait(8)
                peer.send(b"\x1b")
                peer.terminal(b"/allow 1")
            finally:
                release_followup.set()
            peer.terminal(b"Side question finished")
            assert len(script.requests) == 6
            peer.send(b"/side\r")
            peer.terminal(b"SIDE-FOLLOWUP-COMPLETE")
            peer.terminal(b"Enter a follow-up")
            assert len(script.requests) == 6
            assert (workspace / "quote.py").read_text() == fixture.ORIGINAL
            peer.send(b"\x1b")
            peer.terminal(b"/allow 1")
            peer.send(b"/usage run\r")
            peer.terminal("This run · Lite calls · 6".encode())
            peer.terminal("This run · side questions".encode())
            peer.send(b"/usage last\r")
            peer.visible(
                "Current recorded turn ·",
                "Saved model steps · 1 record · 1 provider-reported",
                "Recorded input / output · 20 / 5 tokens · 25 total",
                "Activity · Waiting for approval · /allow 1 or /deny 1",
            )
            assert len(script.requests) == 6
            peer.send(b"/allow 1\r")
            peer.terminal(b"MAIN-EDIT-SETTLED")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        assert len(journal.streams(str(workspace), "coding")) == 2
        if guarded:
            balance = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
            assert len(balance["attempts"]) == 7 and balance["settled"] > 0 and balance["held"] == 0
            assert sum(row["owner"].startswith("btw-") for row in balance["attempts"]) == 4

    assert not script.failures and script.side_steps == 4 and len(script.requests) == 7
    assert (workspace / "quote.py").read_text() == fixture.EXPECTED
    [saved] = (tmp_path / "sessions").glob("*.json")
    assert saved.stem == "owner" and "SIDE-ANSWER-COMPLETE" not in saved.read_text()
    assert replay_marker.encode() not in transcript.read_bytes()


def test_classic_side_question_leaves_the_prompt_history_and_session_clean(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    failed = "Unsettled main question for this fixture."
    settled = "Remember the color for this fixture."
    answer = "COMPLETED-MAIN-HISTORY-BLUE"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            question = messages[-1]["content"]
            previous = json.dumps(messages[:-1])
            if question == failed:
                return fixture.HttpFailure(400, {"message": "The fixture rejected this input."})
            if question == settled:
                return answer
            if question in {"inline side question", "pane side question", "follow-up side question"}:
                assert not body.get("tools")
                assert failed not in previous and "The fixture rejected this input." not in previous
                assert settled in previous and answer in previous
            if question == "inline side question":
                return "INLINE-SIDE-ANSWER"
            if question == "pane side question":
                return "PANE-SIDE-ANSWER"
            if question == "follow-up side question":
                assert "pane side question" in previous and "PANE-SIDE-ANSWER" in previous
                assert "inline side question" not in previous
                return "FOLLOWUP-SIDE-ANSWER"
            assert "side question" not in previous and "SIDE-ANSWER" not in previous
            return "MAIN-CONVERSATION-ANSWER"

    script = Script()
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        with (tmp_path / "wairu.toml").open("a", encoding="utf-8") as config:
            config.write("\n[wairu.side_chat]\nmax_tool_rounds=0\n")
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--provider", "deepseek", "--model", fixture.MODEL, "--session", "owner"]
        with Peer(command, env, workspace, 90, tmp_path / "classic.log") as peer:
            peer.terminal(b"wairu [owner]")
            peer.send(failed.encode() + b"\r")
            peer.terminal(b"wairu [owner]")
            peer.send(settled.encode() + b"\r")
            peer.terminal(answer.encode())
            peer.terminal(b"wairu [owner]")
            peer.send(b"/btw inline side question\r")
            peer.terminal(b"INLINE-SIDE-ANSWER")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/btw\r")
            peer.terminal(b"blank returns to chat")
            peer.send(b"pane side question\r")
            peer.terminal(b"PANE-SIDE-ANSWER")
            peer.terminal(b"blank returns to chat")
            peer.send(b"follow-up side question\r")
            peer.terminal(b"FOLLOWUP-SIDE-ANSWER")
            peer.terminal(b"blank returns to chat")
            peer.send(b"\r")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/usage run\r")
            peer.terminal("This run · Lite calls".encode())
            peer.terminal("This run · side questions".encode())
            peer.terminal(b"wairu [owner]")
            peer.send(b"Only the main chat should be saved.\r")
            peer.terminal(b"MAIN-CONVERSATION-ANSWER")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    history = Path(env["XDG_DATA_HOME"]) / "wairu" / "history"
    prompts = history.read_text()
    assert "Only the main chat should be saved." in prompts and "side question" not in prompts
    assert len(script.requests) == 6 and not script.failures
