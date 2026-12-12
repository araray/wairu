"""Exercise the headless Darwin Swarm through its normal CLI and journal."""

import json
import os
import shlex
import sys
import uuid
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm


@pytest.mark.parametrize("boundary", ["parent", "partial", "seal", "stream-seal", "denied"])
def test_headless_darwin_recovers_its_original_swarm(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    files = {"alpha.txt": "ALPHA-VERIFIED-631", "beta.txt": "BETA-VERIFIED-817"}
    for name, text in files.items():
        (workspace / name).write_text(text + "\n", encoding="utf-8")
    prompt = "Ask two independent reviewers to check the evidence and report both findings."
    assignment = "Review only "
    entered = {name: 0 for name in files}
    parent_calls = 0
    provider = Script()
    parallel = Event()

    def respond(body):
        nonlocal parent_calls
        messages = body["messages"]
        wire = json.dumps(messages)
        names = {tool["function"]["name"] for tool in body.get("tools", ())}
        if any(message["role"] == "user" and prompt in message["content"] for message in messages):
            parent_calls += 1
            if "strategic planning agent" in wire:
                return "1. Run both reviewers.\n2. Report the evidence."
            if parent_calls == 2:
                assert "agent_swarm" in names
                return "assign-reviews", "agent_swarm", {
                    "description": "Two independent file checks",
                    "items": list(files), "prompt_template": assignment + "{{item}}.",
                }
            if boundary == "denied":
                assert "denied by approval policy" in wire or "denied at the saved approval" in wire
            else:
                assert all(value in wire for value in files.values())
                assert "assign-reviews" not in wire or "Executed agent_swarm" in wire
            if "You are a reflective AI agent" in wire:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return "Final Answer: Delivered the recorded review outcome."
        [name] = [name for name in files if assignment + name in wire]
        assert names <= {"read_file_lines"} and prompt not in wire
        entered[name] += 1
        if entered[name] == 1:
            call = "same-reader-id", "read_file_lines", {"path": name, "limit": 1}
            if boundary != "seal":
                return call
            if all(entered.values()):
                parallel.set()

            def respond_after_sibling():
                assert parallel.wait(15)
                return call

            return respond_after_sibling
        assert entered[name] == 2 and files[name] in json.dumps(replacement.native_feedback(messages, "same-reader-id"))
        assert all(value not in wire for other, value in files.items() if other != name)
        return f"Verified {files[name]}\nGOAL_COMPLETE"

    provider.answer = respond
    barrier = tmp_path / "interrupted"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

write = JournalWriter.record

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await write(self, command, kind, body, **kwargs)
    effect = body.get('darwin_effect') or {{}}
    if ({boundary!r} == 'parent' and kind == 'darwin.checkpoint' and effect.get('swarm') and effect['state'] == 'started'
            or {boundary!r} == 'partial' and kind == 'member.result' and body['ordinal'] == 1
            or {boundary!r} in ('seal', 'stream-seal') and kind == 'batch.closed' and body.get('coding_result')):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = checkpoint
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        with profile.open("a") as settings:
            if boundary == "stream-seal":
                settings.write("headless_stream_decision_bytes = 4096\n")
            settings.write(f'\n[wairu.subagents]\nmax_parallel={2 if boundary == "seal" else 1}'
                           '\nallow_tools=["read_file_lines"]\n')
        args = ["--engine", "darwin", "--swarm", "-p", prompt]

        def run(*options):
            return invoke(workspace, env, profile, *options, timeout=90)

        if boundary == "denied":
            output = run(*args, "--output-format", "json")
            assert output.returncode == 0 and not provider.failures, (output.stderr, provider.failures)
            final = json.loads(output.stdout)
            assert final["response"] == "Delivered the recorded review outcome."
            assert not any(entered.values()) and not final["native_effects"]
            return

        args.extend(("--allowed-tools", "agent_swarm", "--output-format", "jsonl"))
        if boundary == "stream-seal":
            args.extend(("--trace-file", str(tmp_path / "trace.jsonl"), "--trace-workers"))
        turn = cut(workspace, env, profile, args, barrier.is_file, cli=launcher, timeout=120)
        assert list(entered.values()) == {"parent": [0, 0], "partial": [2, 0],
                                          "seal": [2, 2], "stream-seal": [2, 2]}[boundary]
        status = json.loads(run("turn", "recovery", turn, "--json").stdout)
        expected = {"parent": "recover_swarm", "partial": "review_swarm"}
        assert status["recovery"]["kind"] == expected.get(boundary, "resume")
        resume = ["--resume-turn", turn, "--output-format", "json"]
        batch = status["swarm_batch"]
        calls = len(provider.requests)
        if boundary == "parent":
            refused = run(*resume, "--swarm-retry", uuid.uuid4().hex)
            assert refused.returncode != 0 and len(provider.requests) == calls
            original_profile = profile.read_bytes()
            try:
                profile.write_bytes(original_profile.replace(b'max_parallel=1', b'max_parallel=2'))
                refused = run(*resume, "--swarm-retry", batch)
                assert "Darwin tool authority changed" in refused.stderr and len(provider.requests) == calls
            finally:
                profile.write_bytes(original_profile)
            resume.extend(("--swarm-retry", batch))
        if boundary == "partial":
            report = json.loads(run("swarm", "recovery", batch).stdout)
            assert report["parent_turn"] == turn and report["parent_surface"] == "headless"
            [choice] = [row for row in report["choices"] if row["action"] == "resume" and not row["retry_unknown"]]
            assert choice["members"] == [2]
            reviewed = shlex.split(choice["command"])
            assert reviewed[1:3] == ["--resume-turn", turn]
            resume.extend(reviewed[3:])
        output = run(*resume)
        assert output.returncode == 0 and not provider.failures, (output.stdout, output.stderr, provider.failures)
        final = json.loads(output.stdout)
        assert final["response"] == "Delivered the recorded review outcome."
        [effect] = final["native_effects"]
        assert effect["tool"] == "agent_swarm" and effect["state"] == "succeeded" and effect["recovered"]
        [swarm] = [call for call in final["tool_calls"] if call["name"] == "agent_swarm"]
        assert swarm["recovered"] and swarm["ok"] and swarm["effect"] == effect["id"]
        journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
        saved = read_swarm(journal, str(workspace), batch)
        assert all(member["state"] == "completed" for member in saved["members"])
        if boundary == "stream-seal":
            assert list((tmp_path / "trace.jsonl.workers").rglob("*.jsonl"))
            assert provider.requests[1]["body"].get("stream") is True
        assert list(entered.values()) == [2, 2]
        calls = len(provider.requests)
        assert json.loads(run(*resume[:4]).stdout) == final and len(provider.requests) == calls
