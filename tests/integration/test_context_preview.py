"""Inspect a draft through AVUI alongside real saved native feedback."""

import json
import re
import sys
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("schema_budget", [0, 2304], ids=["regular", "bounded"])
def test_context_preview_in_avui_does_not_send_or_start_a_cold_tool_source(tmp_path, monkeypatch, schema_budget):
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
            assert ("web_search" in names) == (schema_budget == 0)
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
            if schema_budget:
                config.write(f"tool_schema_budget={schema_budget}\n")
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


def test_tool_schema_budget_defers_native_tools_and_restores_their_selection(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    from llmcore.context.budgeting import estimate_tool_schema_tokens
    from llmcore.tokens import EstimateCounter

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    evidence = "Unique text from a real file read."
    (workspace / "evidence.txt").write_text(evidence + "\n")
    budget = 2304

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.sizes = {"full": [], "compact": []}
            self.mode = "full"

        def answer(self, request):
            messages, tools = request["messages"], request.get("tools", ())
            if fixture.TITLE in json.dumps(messages) and not tools:
                return "Tool schema budget fixture"
            names = {item["function"]["name"] for item in tools}
            size = estimate_tool_schema_tokens(tools, counter=EstimateCounter())
            self.sizes[self.mode].append(size)
            assert {"read_file_lines", "edit_file", "run_command"} <= names
            if self.mode == "compact":
                assert size <= budget and "find_tools" in names
            if result := fixture.native_feedback(messages, "optional-read"):
                assert evidence in result[-1][1]
                return "Verified both file reads."
            if not (read := fixture.native_feedback(messages, "core-read")):
                assert ("read_file" in names) == (self.mode == "full")
                return "core-read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            assert evidence in read[-1][1]
            if self.mode == "compact":
                search = fixture.native_feedback(messages, "discover")
                if not search:
                    assert "read_file" not in names
                    return "discover", "find_tools", {"query": "read_file"}
                result = json.loads(search[-1][1])
                assert result["active"] == ["read_file"] and result["over_budget"] == []
            assert "read_file" in names
            return "optional-read", "read_file", {"path": "evidence.txt"}

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add_call
async def stop_after_search(self, kind, step, wire_id, **body):
    await save(self, kind, step, wire_id, **body)
    if kind == "tool.result" and wire_id == "discover":
        os._exit(75)
CodingReceipts.add_call = stop_after_search
main()
"""

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        original = config.read_text()
        args = ["--config", str(config), "--output-format", "json", "--provider", "deepseek", "--model", fixture.MODEL]
        open_turn = ["--record-turn", "-p", "Read evidence.txt with both file readers."]
        entry = Path(sys.executable).with_name("wairu")
        code, timed_out, output, error = fixture.invoke(entry, [*args, *open_turn], env, workspace, 45)
        assert code == 0 and not timed_out, error.decode()
        assert json.loads(output)["response"] == "Verified both file reads."

        script.mode = "compact"
        config.write_text(original.replace('tool_loop="coding"', f"tool_schema_budget={budget}"))
        code, timed_out, _, error = fixture.invoke(sys.executable, ["-c", cut, *args, *open_turn], env, workspace, 45)
        assert code == 75 and not timed_out, error.decode()
        assert len(script.sizes["compact"]) == 2
        match = re.search(r"Recorded coding turn ([a-f0-9]{32})", error.decode())
        assert match is not None
        config.write_text(original)
        resume = [*args, "--resume-turn", match[1]]
        code, timed_out, output, error = fixture.invoke(entry, resume, env, workspace, 45)
        assert code == 0 and not timed_out, error.decode()
        assert json.loads(output)["response"] == "Verified both file reads."
        assert len(script.sizes["compact"]) == 4 and len(script.sizes["full"]) == 3
        assert script.sizes["compact"][0] < budget < script.sizes["full"][0] and not script.failures
        print(f"Estimated schema tokens by request: {script.sizes}")

        previous = len(script.requests)
        config.write_text(original + "tool_schema_budget=10\n")
        code, timed_out, output, error = fixture.invoke(entry, [*args, *open_turn], env, workspace, 45)
        assert code == 1 and not timed_out, error.decode()
        assert json.loads(output)["state"] == "tool_schema_budget_exceeded"
        assert len(script.requests) == previous
