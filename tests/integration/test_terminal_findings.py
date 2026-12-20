"""Use the normal terminal command, native Swarm and saved findings view."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_findings import FINDINGS_SWARM_EXCERPTS, darwin_history_rows


@pytest.mark.parametrize("mode", ["avui-swarm", "avui-partial", "classic-direct", "classic-unsupported"])
def test_terminal_darwin_findings(tmp_path, monkeypatch, mode):
    swarm = mode.startswith("avui-")
    partial = mode == "avui-partial"
    checked = mode != "classic-unsupported"
    if swarm:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    content = b"answer = 42\n"
    source = workspace / "source.py"
    source.write_bytes(content)
    manifest = workspace / "audit scope.json"
    manifest.write_text(json.dumps({
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(content).hexdigest(), "start": 1, "end": 1}],
        "checks": [{"id": "answer", "question": "Which integer is assigned?", "ranges": [1], "expected_value": 42}],
    }))
    prompt = "Check the assignment. Preserve the author's wording."
    provider = Script()

    def answer(body):
        messages = body["messages"]
        text = "\n".join(str(message["content"]) for message in messages)
        if replacement.TITLE in text:
            return "Check the assignment"
        if prompt not in text:
            if "Read the assignment missing." in text:
                return "Unverified worker text. GOAL_COMPLETE"
            if replacement.native_feedback(messages, "read"):
                assert "answer = 42" in text
                return "Read verified. GOAL_COMPLETE"
            assert "Read the assignment answer." in text
            return "read", "read_file_lines", {"path": "source.py", "offset": 1, "limit": 1}
        if swarm:
            assert all(tool["function"]["name"] == "agent_swarm" for tool in body.get("tools", []))
        if "strategic planning agent" in text:
            return "1. Check the source. 2. Report the typed finding."
        if "You are a reflective AI agent" in text:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        if mode == "classic-direct" and "1|answer = 42" not in text:
            return "read", "read_file_lines", {"path": "source.py", "offset": 1, "limit": 1}
        excerpts = [item[FINDINGS_SWARM_EXCERPTS]["rows"] for item in darwin_history_rows(messages)
                    if FINDINGS_SWARM_EXCERPTS in item]
        if swarm and not excerpts:
            items = ["answer", "missing"] if partial else ["answer"]
            return "review", "agent_swarm", {
                "description": "Check the assignment", "items": items,
                "prompt_template": "Read the assignment {{item}}.",
                "member_required_reads": [[{"path": "source.py", "start": 1, "end": 1}]] * len(items),
            }
        assert excerpts == ([[{"range": 1, "line": 1, "text": "answer = 42"}]] if swarm else [])
        if swarm:
            assert "Unverified worker text" not in text
            assert not body.get("tools")
        return "Final Answer: " + json.dumps({
            "findings": [{"id": "answer", "claim": "The line assigns an integer.", "value": 42,
                          "citation": {"range": 1, "line": 1, "quote": "answer = 42"}}],
        })

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        with profile.open("a") as file:
            file.write('repl_record_turns=true\n\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
                       'max_iterations_per_child=2\n')
        launcher = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "run",
                    "--engine", "darwin", "--session", "findings-review",
                    *(["--tui-backend", "avui"] if swarm else ["--no-tui"])]
        initial = b"Enter sends" if swarm else b">"
        command = f'/findings run "{manifest.name}" --repairs 0'
        command += " --swarm-only" if swarm else ""
        command = f"{command} -- {prompt}\r".encode()
        with Peer(launcher, env, workspace, 90, tmp_path / "review.log") as peer:
            peer.terminal(initial)
            if swarm:
                peer.send(command)
                peer.terminal(b"Enable checked Swarm reads")
                assert not provider.requests
                peer.send(b"/swarm on --require-reads\r")
                peer.terminal(b"Local swarm on.")
            peer.send(command)
            if swarm:
                peer.terminal(b"/deny 1")
                peer.send(b"/allow 1\r")
            peer.terminal(b"tokens:" if checked else b"source unavailable")
        assert not provider.failures, provider.failures
        before = len(provider.requests)
        saved = invoke(workspace, env, profile, "turn", "list")
        [entry] = json.loads(saved.stdout)
        turn = entry["id"]
        source.write_text("answer = 43\n")
        verify = invoke(workspace, env, profile, "turn", "verify-findings", turn, str(manifest), "--json")
        report = json.loads(verify.stdout)
        assert verify.returncode == int(not checked) and report["verified"] == int(checked)
        assert report["observed_lines"] == int(checked)
        if partial:
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.swarm_receipts import read_swarm

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [batch] = journal.streams(str(workspace), "swarm")
            result = read_swarm(journal, str(workspace), batch["id"])
            assert [member["state"] for member in result["members"]] == ["completed", "failed"]
        manifest.unlink()
        with Peer(launcher, env, workspace, 60, tmp_path / "reopened.log") as peer:
            peer.terminal(initial)
            peer.send(b"/findings show\r")
            peer.terminal(b"answer = 42" if checked else b"source unavailable")
        assert len(provider.requests) == before
