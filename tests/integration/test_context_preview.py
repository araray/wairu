"""Inspect a draft through AVUI alongside real saved native feedback."""

import json
import sys
from pathlib import Path
from threading import Lock

import pytest


def test_context_preview_in_avui_does_not_send_or_start_a_cold_tool_source(tmp_path, monkeypatch):
    for package in ("avui", "openai", "mcp"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "WAIRU.md").write_text("Workspace guidance for the preview fixture.")
    evidence = "Unique evidence from the native tool response."
    (workspace / "evidence.txt").write_text(evidence + "\n")
    first, draft = "Read the fixture file.", "Follow up using that file."
    settled, continued = "The first read is settled.", "The follow-up is settled."
    server = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_catalog_server.py"
    calls = tmp_path / "catalog.jsonl"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            messages = request["messages"]
            history = json.dumps(messages)
            if fixture.TITLE in history and not request.get("tools"):
                return "Context preview fixture"
            names = {tool["function"]["name"] for tool in request["tools"]}
            assert {"read_file_lines", "find_tools"} <= names and "demo__record_message" not in names
            assert "Workspace guidance for the preview fixture." in messages[-1]["content"]
            feedback = fixture.native_feedback(messages, "context-read")
            if draft in messages[-1]["content"]:
                assert settled in history and evidence in feedback[-1][1]
                return continued
            if feedback:
                assert feedback[0] == ("call", "read_file_lines") and evidence in feedback[-1][1]
                return settled
            assert first in messages[-1]["content"]
            return "context-read", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write('\n[wairu.project]\nscoped_instructions = true\n[wairu.mcp.servers.demo]\ndeferred = true\n')
            config.write(f'command = {json.dumps(sys.executable)}\n')
            config.write(f'args = {json.dumps([str(server), str(calls), "disconnect"])}\n')
        entry = Path(sys.executable).with_name("wairu")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--record-turns",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL, "--session", "context"]
        session = tmp_path / "sessions" / "context.json"
        journal = tmp_path / "home/.local/share/wairu/journal/sessions.sqlite3"
        with Peer(command, env, workspace, 65, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            count = len(script.requests)
            peer.send(b"/context\r")
            peer.terminal(b"No context from a completed interaction")
            peer.send(f"/context {first}\r".encode())
            peer.terminal(b"Tool source mcp:demo has no current local catalog")
            assert len(script.requests) == count
            assert not calls.with_suffix(".pid").exists() and not session.exists() and not journal.exists()

            peer.send(first.encode() + b"\r")
            peer.terminal(settled.encode())
            peer.terminal(b"turn 1")
            assert calls.with_suffix(".pid").exists()
            before = session.read_bytes()
            count = len(script.requests)
            peer.send(f"/context {draft}\r".encode())
            peer.terminal(b"find_tools")
            peer.send(f"/context --text {draft}\r".encode())
            peer.terminal(evidence.encode())
            peer.terminal(draft.encode())
            assert len(script.requests) == count and session.read_bytes() == before

            peer.send(b"/context\r")
            peer.terminal(b"Interaction usage")
            peer.send(draft.encode() + b"\r")
            peer.terminal(continued.encode())
            peer.terminal(b"turn 2")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert not calls.exists() and not script.failures
