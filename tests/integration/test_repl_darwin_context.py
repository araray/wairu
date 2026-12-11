"""Check request-local workspace guidance at a real REPL provider boundary."""

import json
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script


@pytest.mark.parametrize(("engine", "native_prompt"), [
    ("darwin", True), ("darwin", False), ("auto", True), ("lite", False),
])
def test_installed_repl_pins_workspace_guidance_for_each_turn(tmp_path, monkeypatch, engine, native_prompt):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next" if engine == "auto" else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launchers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    checkout = tmp_path / "checkout"
    workspace = checkout / "nested"
    workspace.mkdir(parents=True)
    replacement.git(checkout, "init", "-q")
    (checkout / "sibling").mkdir()
    traces = tmp_path / "captures"
    traces.mkdir()
    root_rule, original_rule, later_rule, sibling_rule, role_rule = (
        "The private fixture root rule.", "The private fixture nested rule, revision one.",
        "The private fixture nested rule, revision two.", "The private fixture sibling rule.",
        "Use the private fixture review role.",
    )
    nested = workspace / "WAIRU.md"
    (checkout / "AGENTS.md").write_text(root_rule)
    (checkout / "sibling" / "WAIRU.md").write_text(sibling_rule)
    nested.write_text(original_rule)
    (workspace / "datum.txt").write_text("observed fixture datum\n")
    first_prompt = "First read the local file, then compare the fixture and write a detailed report."
    second_prompt = "Inspect the scope revision and give a second report."
    first_reply, second_reply = "First scope answer.", "Second scope answer."
    reads = 0
    correction_seen = False
    provider = Script()

    def answer(body):
        nonlocal reads, correction_seen
        messages = json.dumps(body["messages"])
        if engine != "lite" and "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if engine != "lite" and "strategic planning agent" in messages:
            return "1. Inspect the requested context.\n2. Report the result."
        if second_prompt in messages:
            return f"Final Answer: {second_reply}" if engine != "lite" else second_reply
        if not reads:
            reads += 1
            nested.write_text(later_rule)
            path = "nested/datum.txt" if engine == "darwin" else "datum.txt"
            return "read-scope-datum", "read_file_lines", {"path": path, "offset": 1, "limit": 1}
        if engine == "darwin" and not correction_seen and body.get("tools") and "suggested_path" in messages:
            correction_seen = True
            return "correct-datum-path", "read_file_lines", {"path": "datum.txt", "offset": 1, "limit": 1}
        return f"Final Answer: {first_reply}" if engine != "lite" else first_reply

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + f"""
[wairu.persona]
default = "fixture-reviewer"
[wairu.personas.fixture-reviewer]
system_prompt = {json.dumps(role_rule)}
tool_allow = ["read_file_lines"]
[wairu.project]
git = false
{'scoped_instructions = true' if engine != 'auto' else ''}
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
""")
        if engine == "darwin" and not native_prompt:
            profile.write_text(profile.read_text() + "\n[wairu.darwin]\nrepl_native_decision_prompt = false\n")
        command = [str(entry), "--config", str(profile), "run", "--engine", engine, "--tui-backend", "avui",
                   "--no-record-turns"]
        if engine != "lite":
            command.extend(["--trace-dir", str(traces), "--trace-context", "--trace-http"])
        with Peer(command, env, workspace, 120, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(first_prompt.encode() + b"\r")
            peer.terminal(first_reply.encode())
            boundary = len(provider.requests)
            if engine != "auto":
                peer.send(second_prompt.encode() + b"\r")
                peer.terminal(second_reply.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not provider.failures and reads == 1
    first, second = provider.requests[:boundary], provider.requests[boundary:]
    assert correction_seen is (engine == "darwin")
    assert len(first) >= (3 if engine != "lite" else 2)
    assert any("observed fixture datum" in json.dumps(row["body"]["messages"]) for row in first)
    for rows, chosen_rule, excluded_rule in ((first, original_rule, later_rule), (second, later_rule, original_rule)):
        for row in rows:
            messages = json.dumps(row["body"]["messages"])
            assert sibling_rule not in messages
            assert messages.count(root_rule) == messages.count(chosen_rule) == messages.count(role_rule) == 1
            assert messages.index(root_rule) < messages.index(chosen_rule)
            assert excluded_rule not in messages
            assert ("Current turn request follows." in messages) is (engine == "lite")
            if engine != "lite":
                assert "paths relative to the launch directory" in messages
                assert "Wairu has already read the instruction files listed below" in messages
                if row["body"].get("tools"):
                    assert ("send one native function call" in messages) is native_prompt
                    assert ("Use the ReAct format" in messages) is not native_prompt
    if engine != "auto":
        assert second
    captures = list(traces.glob("*.jsonl"))
    if engine != "lite":
        assert captures
    for capture in captures:
        contents = capture.read_bytes()
        assert all(marker.encode() not in contents for marker in (root_rule, original_rule, later_rule, role_rule))
