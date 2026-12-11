"""Start another conversation in the same installed terminal."""

import json
import stat
import sys
from base64 import b64decode
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("backend", ["classic", "avui"])
def test_new_conversation_keeps_the_route_and_leaves_history_reopenable(tmp_path, monkeypatch, backend):
    pytest.importorskip("openai")
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires a Wairu installation")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.session_history import browse_sessions, show_session

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            messages = json.dumps(request["messages"])
            assert request["model"] == "deepseek-v4-flash"
            if "reopen marker" in messages:
                assert "original marker" in messages and "ORIGINAL-REPLY" in messages
                assert "fresh marker" not in messages and "FRESH-REPLY" not in messages
                return "REOPENED-REPLY"
            if "fresh marker" in messages:
                assert "original marker" not in messages and "ORIGINAL-REPLY" not in messages
                return "FRESH-REPLY"
            assert "original marker" in messages
            return "ORIGINAL-REPLY"

    script = Script()
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "draft.gif").write_bytes(b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"))
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share" / "tiktoken")
        launch = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                  "--record-turns", "--session", "previous"]
        if backend == "avui":
            launch.extend(("--tui-backend", "avui"))
        with Peer(launch, env, workspace, 80, tmp_path / "terminal.log") as peer:
            prompt = b"Enter sends" if backend == "avui" else b"wairu [previous]"
            peer.terminal(prompt)
            peer.send(b"/model deepseek:deepseek-v4-flash --effort max\r")
            peer.terminal(b"Route selected")
            if backend == "classic":
                peer.terminal(prompt)
            worker = "Default worker route · deepseek:deepseek-v4-pro".encode()
            peer.send(b"/secondary-model deepseek:deepseek-v4-pro\r")
            peer.terminal(worker)
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"Remember the original marker.\r")
            peer.terminal(b"ORIGINAL-REPLY")
            peer.terminal(b"turn 1" if backend == "avui" else prompt)
            peer.send(b"/rename Design review\r")
            peer.terminal(b"Title set")
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b'/export-md "first conversation.md"\r')
            peer.terminal(b"Exported 2 messages")
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"/image draft.gif\r")
            peer.terminal(b"1 staged image" if backend == "avui" else b"Attached draft.gif")
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"/new\r")
            refusal = b"Clear staged images with /image clear"
            assert peer.terminal(refusal, b"Starting a fresh one", b"Started a fresh conversation") == refusal
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"/image list\r")
            peer.terminal(b"1. image/gif")
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"/image clear\r")
            peer.terminal(b"Cleared staged images")
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"/new\r")
            if backend == "avui":
                peer.terminal(b"Started a fresh conversation")
            else:
                peer.terminal(b"wairu [")
            peer.send(b"/secondary-model show\r")
            peer.terminal(worker)
            if backend == "classic":
                peer.terminal(b"wairu [")
            peer.send(b"Report on the fresh marker.\r")
            peer.terminal(b"FRESH-REPLY")
            peer.terminal(b"turn 1" if backend == "avui" else b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        reopen = [*launch, "--provider", "deepseek", "--model", "deepseek-v4-flash"]
        with Peer(reopen, env, workspace, 50, tmp_path / "reopened.log") as peer:
            peer.terminal(prompt)
            peer.send(b"/secondary-model show\r")
            peer.terminal(worker)
            if backend == "classic":
                peer.terminal(prompt)
            peer.send(b"Check the reopen marker.\r")
            peer.terminal(b"REOPENED-REPLY")
            peer.terminal(b"turn 2" if backend == "avui" else prompt)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and len(script.requests) == 3
    for request in script.requests[:2]:
        assert request["body"]["reasoning_effort"] == "max"
    path = workspace / "first conversation.md"
    assert path.read_text() == "# Wairu conversation\n\n## User\n\nRemember the original marker.\n\n## Assistant\n\nORIGINAL-REPLY\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    old = show_session(journal, str(workspace), "previous")
    assert old["title"] == "Design review"
    assert [turn["response"] for turn in old["turns"]] == ["ORIGINAL-REPLY", "REOPENED-REPLY"]
    [previous, fresh] = browse_sessions(journal, str(workspace))["sessions"]
    assert previous["session_id"] == "previous" and fresh["preview"] == "FRESH-REPLY"
    assert fresh["session_id"] != "previous" and fresh["settled_turns"] == 1


def test_new_conversation_leaves_a_parked_approval_with_its_original_session(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires a Wairu installation")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.session_history import show_session

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            return "reviewed-edit", "edit_file", {
                "path": "record.txt", "edits": [{"old": "before", "new": "approved"}],
            }

    script = Script()
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "record.txt"
    target.write_text("before\n")
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        command = [
            str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
            "--provider", "deepseek", "--model", fixture.MODEL, "--record-turns", "--tui-backend", "avui",
            "--session", "previous",
        ]
        with Peer(command, env, workspace, 45, tmp_path / "parked.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Propose the edit to record.txt.\r")
            peer.terminal(b"/allow 1")
            peer.kill()
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        original = show_session(journal, str(workspace), "previous")
        assert original["state"] == "pending"

        with Peer(command, env, workspace, 45, tmp_path / "fresh.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/new\r")
            peer.terminal(b"Started a fresh conversation")
            peer.terminal(original["resume_turn_id"].encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert len(script.requests) == 1 and not script.failures
    assert target.read_text() == "before\n"
    assert show_session(journal, str(workspace), "previous") == original
