"""Exercise journaled interactive Darwin turns at the native write boundary."""

import asyncio
import hashlib
import json
import os
import re
import select
import shlex
import subprocess
import sys
import time
from base64 import b64encode
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.trace import inspect_trace

COORDINATION_TERMINAL_TIMEOUT = 120


def _capture_post_tool(tmp_path, workspace, profile):
    recorded = tmp_path / "post-tool-ran"
    hook = workspace / "post.py"
    hook.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "summary = json.load(sys.stdin)\n"
        "summary['risk'] = os.environ['WAIRU_TOOL_RISK']\n"
        f"with Path({str(recorded)!r}).open('a') as file: print(json.dumps(summary), file=file)\n"
    )
    with profile.open("a") as stream:
        stream.write("\n[wairu.hooks]\npost_tool = " + json.dumps([sys.executable, "-B", str(hook)]) + "\n")
    return recorded


def _recorded_darwin_status(workspace, env, profile):
    [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
    return json.loads(invoke(workspace, env, profile, "turn", "show", turn["id"]).stdout)


def _vision_profile(root, endpoint):
    env, profile = profile_for(root, endpoint)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
    profile.write_text(profile.read_text() + f'''
[providers.openai]
base_url = "{endpoint}/v1"
api_key = "loopback-vision-fixture"
default_model = "gpt-4o-mini"
''')
    return env, profile


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
@pytest.mark.parametrize("engine", ["darwin", "auto"])
def test_terminal_darwin_replays_staged_images_after_owner_exit(tmp_path, monkeypatch, launcher, engine):
    if launcher == "wairu-next":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    png = b"\x89PNG\r\n\x1a\nterminal image fixture"
    gif = b"GIF89asecond terminal image"
    for name, content in (("draft.png", png), ("draft.gif", gif)):
        (workspace / name).write_bytes(content)
    expected = [
        f"data:{mime};base64,{b64encode(content).decode()}"
        for mime, content in (("image/png", png), ("image/gif", gif))
    ]
    caption = ("Analyze the attached screenshots and create a comprehensive report with recommendations."
               if engine == "auto" else "Describe the attached example.")
    started, release = Event(), Event()
    provider = Script()

    def hold():
        started.set()
        release.wait(30)

    def answer(body):
        if len(provider.requests) == 1:
            return hold
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Describe the fixture."
        return "Final Answer: The recorded image draft arrived."

    provider.answer = answer
    entry = Path(sys.executable).with_name(launcher)
    assert entry.is_file()
    with replacement.serve(provider) as endpoint:
        env, profile = _vision_profile(tmp_path, endpoint)
        model = "auto" if engine == "auto" else "gpt-4o-mini"
        command = [str(entry), "--config", str(profile), "run", "--engine", engine, "--session", "vision-fixture",
                   "--provider", "openai", "--model", model]
        if engine == "auto":
            command.append("--record-turns")
            with profile.open("a") as settings:
                settings.write('''
[wairu.router]
enabled = true
[wairu.model_tiers]
fast = {provider = "deepseek", model = "deepseek-chat"}
balanced = {provider = "deepseek", model = "deepseek-chat"}
capable = {provider = "deepseek", model = "deepseek-chat"}
''')
        classic = launcher == "wairu"
        if classic:
            command.append("--no-tui")
        ready = b"wairu [vision-fixture]>" if classic else b"Enter sends"
        try:
            with Peer(command, env, workspace, 35, tmp_path / "original.log", dimensions=(24, 80)) as peer:
                peer.terminal(ready)
                peer.send(b"/image draft.png\r")
                peer.terminal(b"Attached draft.png" if classic else b"1 staged image")
                if engine == "auto":
                    peer.send(f"/context {caption}\r".encode())
                    peer.terminal("Auto preview · recorded Darwin".encode())
                    peer.terminal("Staged images · 1".encode())
                    assert not provider.requests
                peer.send(f"/image draft.gif {caption}\r".encode())
                assert started.wait(18), "Darwin did not send the image prompt"
                peer.kill()
        finally:
            release.set()

        for file in workspace.glob("draft.*"):
            file.unlink()
        status = _recorded_darwin_status(workspace, env, profile)
        assert status["state"] == "open"
        assert status["terminal_images"] == {"count": 2, "bytes": len(png) + len(gif)}
        assert len(provider.requests) == 1

        with Peer(command, env, workspace, 40, tmp_path / "resumed.log", dimensions=(24, 80)) as peer:
            peer.terminal(ready)
            peer.send(b"/recovery\r")
            peer.terminal(b"Saved images 2")
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Darwin model attempt 1 is unconfirmed")
            assert len(provider.requests) == 1
            peer.send(b"/resume-turn --retry-provider-at 1\r")
            peer.terminal(b"The recorded image draft arrived.")

        assert not provider.failures
        assert _recorded_darwin_status(workspace, env, profile)["state"] == "completed"
        for row in provider.requests[:2]:
            assert row["body"]["model"] == "gpt-4o-mini"
            request = row["body"]
            parts = [part for message in request["messages"] if isinstance(message["content"], list)
                     for part in message["content"]]
            assert [part["image_url"]["url"] for part in parts if part["type"] == "image_url"] == expected
            assert caption in json.dumps(parts)
        for log in tmp_path.glob("*.log"):
            assert all(data.encode() not in log.read_bytes() for data in expected)


@pytest.mark.parametrize("queue_in_next", [False, True], ids=["classic-to-next", "next-to-classic"])
@pytest.mark.parametrize("run_engine", ["darwin", "auto"])
def test_darwin_queued_image_survives_two_terminal_exits(tmp_path, monkeypatch, queue_in_next, run_engine):
    pytest.importorskip("avui")
    from wairu.sessions.followups import ConversationFollowups
    from wairu.sessions.journal import SessionJournal

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "sample.png"
    image = b"\x89PNG\r\n\x1a\nqueued terminal image"
    source.write_bytes(image)
    original = "Explain the queued screenshot."
    caption = ("Analyze the screenshot and create a comprehensive report with recommendations."
               if run_engine == "auto" else "Explain the screenshot and summarize.")
    captured, release = Event(), Event()
    provider = Script()

    def hold():
        captured.set()
        release.wait(30)

    def answer(body):
        if len(provider.requests) == 1:
            return hold
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Review the screenshot."
        return "Final Answer: The queued image survived."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = _vision_profile(tmp_path, endpoint)
        parent = "durable-vision"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        queue = ConversationFollowups(journal, str(workspace), parent)

        def peer(next_ui, name, engine=run_engine):
            entry = Path(sys.executable).with_name("wairu-next" if next_ui else "wairu")
            command = [str(entry), "--config", str(profile), "run", "--engine", engine, "--session", parent,
                       "--provider", "openai", "--model", "gpt-4o-mini",
                       "--record-turns" if engine == "auto" else "--no-record-turns"]
            if not next_ui:
                command.append("--no-tui")
            return Peer(command, env, workspace, 45, tmp_path / f"{name}.log", dimensions=(24, 80))

        def ready(host, next_ui):
            host.terminal(b"Enter sends" if next_ui else b"wairu [durable-vision]>")

        queue_engine = "lite" if queue_in_next and run_engine == "darwin" else run_engine
        with peer(queue_in_next, "queue", queue_engine) as host:
            ready(host, queue_in_next)
            host.send(b"/queue pause\r")
            host.terminal(b"queue is empty")
            host.send(b"/image sample.png\r")
            host.terminal(b"1 staged image" if queue_in_next else b"Attached sample.png")
            host.send(f"/queue add {original}\r".encode())
            host.terminal(b"Follow-ups")
            if queue_engine == "lite":
                assert not queue.entries()
                host.send(b"/engine darwin\r")
                host.terminal(b"Engine switched to 'darwin'")
                host.send(b"/queue list\r")
                host.terminal(b"Follow-ups")
            [waiting] = queue.entries()
            assert waiting.text == original and waiting.state == "paused" and waiting.image_count == 1
            assert not provider.requests
            host.kill()

        source.unlink()
        try:
            with peer(not queue_in_next, "admit") as host:
                ready(host, not queue_in_next)
                host.send(f"/queue edit {waiting.turn_id[:8]} {caption}\r".encode())
                host.terminal(b"Follow-ups")
                [edited] = queue.entries()
                assert edited.text == caption and edited.turn_id == waiting.turn_id and edited.image_count == 1
                assert not provider.requests
                host.send(b"/queue resume\r")
                assert captured.wait(18)
                assert not queue.entries()
                host.kill()
        finally:
            release.set()

        status = _recorded_darwin_status(workspace, env, profile)
        assert status["turn_id"] == waiting.turn_id and status["state"] == "open" and status["local_followup"]
        assert status["terminal_images"] == {"count": 1, "bytes": len(image)}
        with peer(not queue_in_next, "recover") as host:
            ready(host, not queue_in_next)
            host.send(b"/resume-turn\r")
            host.terminal(b"Darwin model attempt 1 is unconfirmed")
            assert len(provider.requests) == 1
            host.send(b"/resume-turn --retry-provider-at 1\r")
            host.terminal(b"The queued image survived.")

        assert not provider.failures and not queue.entries()
        assert _recorded_darwin_status(workspace, env, profile)["state"] == "completed"
        assert provider.requests[0] == provider.requests[1]
        messages = json.dumps(provider.requests[0]["body"]["messages"])
        assert f"data:image/png;base64,{b64encode(image).decode()}" in messages
        assert caption in messages and original not in messages


@pytest.mark.parametrize("boundary", ["settled-direct", "supervisor-exit"])
def test_reopened_darwin_repair_receives_the_previous_terminal_verifier_diagnosis(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    from tests.integration.test_recorded_darwin import hold_verifier_job_checkpoint

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger, barrier = tmp_path / "checks", tmp_path / "exit-barrier"
    diagnostic = "Set candidate to AFTER."
    secret = "sk-fixtureNeverCarryThisValue"
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as stream: print(value, file=stream)\n"
        f"if value != 'AFTER':\n    print({f'{diagnostic} token={secret}'!r})\n    raise SystemExit(7)\n"
    )
    repair_inputs = []

    class VerifierScript(Script):
        def answer(self, body):
            wire = json.dumps(body["messages"])
            if "strategic planning agent" in wire:
                return "1. Inspect the saved evidence.\n2. Report the result."
            if "You are a reflective AI agent" in wire:
                return "STEP_COMPLETED: no\nPROGRESS: 0.5"
            if "Repair the previous failure." not in wire:
                return "Final Answer: The candidate is ready to check."
            repair_inputs.append(diagnostic in wire)
            if diagnostic not in wire:
                return "Final Answer: No saved diagnostic."
            assert secret not in wire and "token=[REDACTED]" in wire
            if target.read_text() == "BEFORE\n":
                return "repair", "patch_file", {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
            return "Final Answer: The candidate repair is ready."

    provider = VerifierScript()
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        config = profile.read_text() + "repl_record_turns = true\nrepl_max_iterations = 6\n"
        if boundary == "settled-direct":
            config = config.replace("[wairu.protocol]\n", "[wairu.protocol]\nsupervise_required_check = false\n")
        profile.write_text(config)
        cli = [str(Path(sys.executable).with_name("wairu"))]
        args = ["--config", str(profile), "run", "--engine", "darwin", "--session", "repair-diagnosis",
                "--tui-backend", "avui", "--require-check", f"{shlex.quote(sys.executable)} -B verify.py"]
        opening = cli if boundary == "settled-direct" else hold_verifier_job_checkpoint(barrier)
        with Peer([*opening, *args], env, workspace, 60, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Check the candidate.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            if boundary == "supervisor-exit":
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.04)
                assert barrier.is_file() and ledger.read_text() == "BEFORE\n"
                peer.kill()
            else:
                peer.terminal(b"Required shell check failed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
        before = len(provider.requests)
        with Peer([*cli, *args], env, workspace, 60, tmp_path / "repair.log") as peer:
            peer.terminal(b"Enter sends")
            if boundary == "supervisor-exit":
                peer.send(b"/resume-turn\r")
                peer.terminal(b"Required shell check failed")
                assert len(provider.requests) == before
            assert _recorded_darwin_status(workspace, env, profile)["required_check"]["exit_code"] == 7
            peer.send(b"Repair the previous failure.\r")
            observed = peer.terminal(b"/allow 1", b"No saved diagnostic")
            assert observed == b"/allow 1" and repair_inputs == [True], repair_inputs
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            peer.send(b"/allow 2\r")
            peer.terminal(b"Required shell check passed")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert target.read_text() == "AFTER\n" and ledger.read_text().splitlines() == ["BEFORE", "AFTER"]
    assert not provider.failures and secret not in json.dumps(provider.requests)


@pytest.mark.parametrize("surface", ["cli", "avui", "picker-file", "picker-unknown"])
def test_interactive_darwin_accepts_an_operator_observation_after_shell_interruption(tmp_path, monkeypatch, surface):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ledger, release = tmp_path / "runs", tmp_path / "release"
    evidence = "Owner inspected the interrupted command."
    (workspace / "job.py").write_text(
        "import time\nfrom pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as file: print('started', file=file)\n"
        "until = time.monotonic() + 45\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < until: time.sleep(0.025)\n"
    )
    command = f"{shlex.quote(sys.executable)} -B job.py"
    arguments = {"command": command, "timeout": 60, "output_tail_lines": 2}
    provider = Script()
    decisions = []
    reflected_observation = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert not decisions
            return "1. Run the local check.\n2. Report its result."
        if "You are a reflective AI agent" in messages:
            if len(decisions) == 1:
                assert "operator_observation" in messages and evidence in messages
                reflected_observation.append(messages)
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        decisions.append(body)
        if len(decisions) == 1:
            return "original-shell", "run_command", arguments
        assert "operator_observation" in messages and evidence in messages
        assert "saved_shell_exit" not in messages
        if len(decisions) == 2:
            return "repeat-shell", "run_command", {**arguments, "output_tail_lines": 8}
        assert "settled during recovery" in messages
        return "Final Answer: Used the original operator observation."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\n")
        post_hook = _capture_post_tool(tmp_path, workspace, profile)
        options = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "operator-shell"]
        try:
            with Peer(options, env, workspace, 60, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Run the original shell check once.\r")
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                while not ledger.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert ledger.is_file()
                started = _recorded_darwin_status(workspace, env, profile)
                turn, effect, cursor = started["turn_id"], started["effect"]["id"], started["through_seq"]
                resolve = ("turn", "resolve-shell", turn, effect, "--at")
                blocked = invoke(workspace, env, profile, *resolve, str(cursor), "--unknown", evidence)
                peer.kill()
        finally:
            release.touch()
        assert len(provider.requests) == 2
        state = _recorded_darwin_status(workspace, env, profile)
        assert state.get("resolvable_shell") == effect, "The interrupted terminal shell needs an operator observation"
        assert state["through_seq"] == cursor and blocked.returncode and "coordinator owns" in blocked.stderr
        stale = invoke(workspace, env, profile, *resolve, str(cursor - 1), "--unknown", evidence)
        assert stale.returncode and "current recovery cursor" in stale.stderr
        inspection = invoke(workspace, env, profile, "turn", "recovery", turn)
        assert inspection.returncode == 0 and "wairu turn resolve-shell" in inspection.stdout

        observation = tmp_path / "result.json"
        observation.write_text(json.dumps({"returncode": 7, "stdout": "", "stderr": evidence}))
        picker = surface.startswith("picker-")
        with Peer(options, env, workspace, 60, tmp_path / "resumed.log", screen=picker) as peer:
            peer.terminal(b"Enter sends")
            if picker:
                peer.send(b"/recovery pick\r")
                peer.visible("Darwin turn recovery", "Refresh recovery")
                assert "Supply observed shell result" in peer.screen.plain_text(), "Missing Darwin shell observation action"
                if surface == "picker-file":
                    peer.send(b"\r")
                    peer.visible("Open observed shell result")
                    peer.send(b"../result.json\r")
                else:
                    peer.send(b"\x1b[B\r")
                    peer.visible("Record unknown shell outcome", "Enter a reason")
                    peer.send(evidence.encode() + b"\r")
                peer.visible("Review observed shell result", "job.py", evidence, "Record observation")
                before_confirmation = _recorded_darwin_status(workspace, env, profile)
                assert before_confirmation["through_seq"] == cursor and len(provider.requests) == 2
                observation.write_text(json.dumps({"returncode": 0, "stdout": "Changed after preview", "stderr": ""}))
                peer.send(b"\x1b[B\r")
                peer.visible("Resume saved turn", "Recorded")
            elif surface == "avui":
                peer.send(b"/recovery\r")
                peer.terminal(b"/resolve-shell")
                peer.send(f'/resolve-shell {turn} {effect} {cursor} --unknown "{evidence}"\r'.encode())
                peer.terminal(b"Recorded unknown shell outcome")
            else:
                cli_resolve = (*resolve, str(cursor), "--result", str(observation))
                saved = invoke(workspace, env, profile, *cli_resolve)
                assert saved.returncode == 0, saved.stderr
                repeated = invoke(workspace, env, profile, *cli_resolve)
                assert repeated.returncode == 0 and json.loads(repeated.stdout) == json.loads(saved.stdout)
            observed = _recorded_darwin_status(workspace, env, profile)
            receipt = observed["shell_owner_observation"]
            assert receipt["sequence"] == cursor + 1 and observed["pending_shell_observation"] == effect
            assert receipt["outcome"] == ("unknown" if surface in {"avui", "picker-unknown"} else "observed")
            assert "last_shell_exit" not in observed and len(provider.requests) == 2
            peer.send(b"\r" if picker else b"/resume-turn\r")
            assert peer.terminal(b"Used the original operator observation.", b"/allow 1") == b"Used the original operator observation."
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        settled = _recorded_darwin_status(workspace, env, profile)
        assert settled["state"] == "completed" and settled["shell_owner_observation"] == receipt
        assert ledger.read_text().splitlines() == ["started"] and not post_hook.exists()
        assert len(reflected_observation) == 1 and not provider.failures


def test_avui_recovers_darwin_input_preflight_without_resend(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        with profile.open("a") as settings:
            settings.write("repl_record_turns = true\nmax_phase_input_tokens = 1\n")
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(profile),
                   "run", "--engine", "darwin", "--tui-backend", "avui", "--session", "context-limit"]
        with Peer(command, env, workspace, 85, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Plan the next edit.\r")
            peer.terminal(b"The model request was not sent.")
            peer.send(b"/context --recovery\r")
            peer.terminal(b"Context recovery")
            peer.terminal(b"The model request was not sent.")
            peer.send(b"/resume-turn\r")
            peer.terminal(b"The turn keeps its original")
            saved = _recorded_darwin_status(workspace, env, profile)
            assert saved["last_context_preflight"]["request_not_sent"] is True
            assert saved["pending_provider_at"] is None
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        rollup = invoke(workspace, env, profile, "session", "usage", "context-limit")
        assert rollup.returncode == 0, rollup.stderr
        report = json.loads(rollup.stdout)
        assert report["turns_by_engine"] == {"darwin": 1}
        assert report["model_requests"] == {"not sent": 1}
        assert report["model_steps"]["steps"] == 0
        assert report["model_steps"]["total_tokens"] is None
        assert provider.requests == []


def test_avui_resumes_recorded_darwin_schema_on_the_original_route(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from wairu.host.client import HostConnectionError, connect_host
    from wairu.host.protocol import HostError
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.response_schema import ResponseSchema

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("ORIGINAL_DARWIN_EVIDENCE\n")
    schema = ResponseSchema({"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]})
    schema_file = workspace / "answer.schema.json"
    schema_file.write_text(schema.text)
    requested, release = Event(), Event()
    provider = Script()
    corrections = []
    value = {"finding": "GOAL_COMPLETE belongs in this value."}

    def drop_reply():
        requested.set()
        release.wait(COORDINATION_TERMINAL_TIMEOUT)
        return None

    def answer(body):
        context = json.dumps(body["messages"])
        if "strategic planning agent" in context:
            return "1. Read the scoped evidence.\n2. Report the finding."
        if "The previous final answer did not satisfy the JSON Schema" in context:
            corrections.append(body)
            assert "ORIGINAL_DARWIN_EVIDENCE" in context and "CHANGED_AFTER_READ" not in context
            assert not body.get("tools") and body.get("response_format") == schema.native_repair_format()
            return drop_reply if len(corrections) == 1 else json.dumps(value)
        assert "validates against the following JSON Schema" in context
        if "ORIGINAL_DARWIN_EVIDENCE" not in context:
            return "read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
        return 'Final Answer: {"finding": 7}'

    provider.answer = answer
    cut = """\
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
base = DarwinRecording.checkpoint
async def checkpoint(self, *, extra, **kwargs):
    await base(self, extra=extra, **kwargs)
    if os.environ['WAIRU_TEST_CUT'] in extra:
        os._exit(72)
DarwinRecording.checkpoint = checkpoint
main()
"""
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        settings = profile.read_text().replace('default_provider="deepseek"', 'default_provider="schema-peer"')
        settings = settings.replace('[providers.deepseek]',
                                    '[providers.schema-peer]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536')
        settings = settings.replace('tool_loop="coding"', 'tool_loop="coding"\ninteractive_native_response_repair=true')
        profile.write_text(settings + "repl_record_turns = true\nrepl_max_model_attempts = 8\n")
        flags = ["--config", str(profile), "run", "--engine", "darwin", "--session", "schema-owner", "--tui-backend", "avui"]
        start = [sys.executable, "-B", "-c", cut, *flags, "--response-schema", str(schema_file)]
        with Peer(start, {**env, "WAIRU_TEST_CUT": "response_repair"}, workspace, 120, tmp_path / "opening.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"Read the evidence and report a typed finding.\r")
            assert owner.process.wait(timeout=70) == 72
        assert corrections == [] and len(provider.requests) == 3
        schema_file.unlink()
        (workspace / "evidence.txt").write_text("CHANGED_AFTER_READ\n")
        profile.write_text(profile.read_text().replace("interactive_native_response_repair=true",
                                                      "interactive_native_response_repair=false"))

        try:
            with Peer([str(entry), *flags], env, workspace, 120, tmp_path / "unconfirmed.log") as owner:
                owner.terminal(b"Enter sends")
                owner.send(b"/recovery\r")
                owner.terminal(b"Saved native JSON Schema correction")
                owner.send(b"/resume-turn\r")
                assert requested.wait(timeout=65)
                owner.kill()
        finally:
            release.set()
        with Peer([sys.executable, "-B", "-c", cut, *flags], {**env, "WAIRU_TEST_CUT": "structured_outcome"},
                  workspace, 120, tmp_path / "retried.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"/resume-turn\r")
            owner.terminal(b"Darwin model attempt 4 is unconfirmed")
            assert len(corrections) == 1
            owner.send(b"/resume-turn --retry-provider-at 4\r")
            assert owner.process.wait(timeout=65) == 72
        assert len(corrections) == 2 and corrections[0] == corrections[1] and not provider.failures

    with Peer([str(entry), *flags], env, workspace, 120, tmp_path / "offline.log") as owner:
        owner.terminal(b"Enter sends")
        owner.send(b"/resume-turn\r")
        owner.terminal(b"GOAL_COMPLETE belongs in this value.")
        owner.send(b"/quit\r")
        assert owner.process.wait(timeout=16) == 0
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [turn] = journal.streams(str(workspace), "darwin-interactive")
    recording = find_darwin_recording(turn["id"], journal=journal, workspace=str(workspace), include_interactive=True)
    recording.load()
    assert recording.completed["structured_response"] == value
    assert recording.completed["response_validation"] == {"status": "valid", "repair_attempts": 1, "schema_sha256": schema.digest}
    assert len(recording.completed["tool_calls"]) == 1 and recording.completed["usage"]["model_attempts"] == 5

    async def read_saved():
        command = (str(entry), "host")
        turn, closing = recording.writer.id, recording.writer.tail
        async with connect_host(workspace, command=command, env=env, read_only=True, request_timeout=45) as client:
            assert client.hello["transcript_darwin"] == 1
            prefix = await client.turn_transcript_snapshot(turn, through=closing - 1)
            assert prefix["turn_state"] == "open" and prefix["through_seq"] == closing - 1
            assert [row["kind"] for row in prefix["records"]] == ["turn.opened"]
            assert await client.transcript_window(turn, limit=1) == {
                "turn_id": turn, "after": closing - 1, "through": closing, "pending_approvals": [],
            }
            pages = [page async for page in client.transcript_pages(turn, limit=1, follow=True)]
            opened, answer = [row for page in pages for row in page["records"]]
            assert opened["text"] == "Read the evidence and report a typed finding."
            assert pages[-1]["turn_state"] == "closed" and answer["seq"] == closing
            assert answer["engine"] == "darwin" and json.loads(answer["text"]) == value
            assert all("ORIGINAL_DARWIN_EVIDENCE" not in json.dumps(page) for page in pages)
            _, data = await client.transcript_text_range(turn, closing, limit=21, expected=answer)
            assert data == answer["text"].encode()[:21]
            result = await client.read_structured_response(turn, closing,
                                                          expected_schema_sha256=schema.digest)
            assert result == {"structured_response": value, "response_validation": recording.completed["response_validation"]}
            with pytest.raises(HostConnectionError, match="differs from the expected schema"):
                await client.read_structured_response(recording.writer.id, recording.writer.tail,
                                                      expected_schema_sha256="0" * 64)
            with pytest.raises(HostError, match="No settled structured response"):
                await client.read_structured_response(recording.writer.id, recording.writer.tail - 1)
        async with connect_host(tmp_path, command=command, env=env, read_only=True, request_timeout=45) as other:
            with pytest.raises(HostError, match="No settled structured response"):
                await other.read_structured_response(recording.writer.id, recording.writer.tail)
            with pytest.raises(HostError, match="Unknown stream"):
                await other.transcript_text_range(turn, closing)

    asyncio.run(read_saved())


@pytest.mark.parametrize("terminal", ["avui", "classic"])
def test_terminal_schema_command_publishes_only_valid_darwin_json(tmp_path, monkeypatch, terminal):
    if terminal == "avui":
        pytest.importorskip("avui")
    from wairu.host.client import connect_host
    from wairu.repl.transcript import recorded_darwin_rows
    from wairu.sessions.darwin_dialogue import read_dialogue
    from wairu.sessions.journal import SessionJournal

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    schema_file = workspace / "answer.schema.json"
    schema_file.write_text('{"type":"object","properties":{"finding":{"type":"string"}},"required":["finding"]}')
    provider = Script()

    def answer(body):
        context = json.dumps(body["messages"])
        if "strategic planning agent" in context:
            return "1. Answer the fixture."
        if "The previous final answer did not satisfy the JSON Schema" in context:
            assert not body.get("tools")
            return "PRIVATE_INVALID_CORRECTION"
        if "Provide a deliberately invalid example" in context:
            return 'Final Answer: {"finding": 7, "marker":"PRIVATE_INVALID_DRAFT"}'
        return 'Final Answer: {"finding":"Literal GOAL_COMPLETE in the answer"}'

    provider.answer = answer
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\n")
        backend = ["--tui-backend", "avui"] if terminal == "avui" else ["--no-tui"]
        ready = b"Enter sends" if terminal == "avui" else b"wairu [schema-command]>"
        flags = ["--config", str(profile), "run", "--engine", "darwin", "--session", "schema-command", *backend]
        with Peer([str(entry), *flags], env, workspace, 120, tmp_path / "schema.log") as owner:
            owner.terminal(ready)
            owner.send(f"/schema {shlex.quote(str(schema_file))}\r".encode())
            owner.terminal(b"for new turns")
            owner.send(b"Provide a valid structured finding.\r")
            owner.terminal(b"Literal GOAL_COMPLETE in the answer")
            owner.send(b"Provide a deliberately invalid example.\r")
            owner.terminal(b"The model did not produce a valid structured response")
            owner.send(b"/schema off\r")
            owner.terminal(b"Response schema off for new turns")
            owner.send(b"/quit\r")
            assert owner.process.wait(timeout=16) == 0
    assert b"PRIVATE_INVALID" not in (tmp_path / "schema.log").read_bytes() and not provider.failures
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    settled = read_dialogue(journal, str(workspace), "schema-command", limit=3)
    assert len(settled) == 1 and "Literal GOAL_COMPLETE" in settled[0]["response"]
    display = read_dialogue(journal, str(workspace), "schema-command", limit=3, include_darwin_diagnostics=True)
    failed, _ = display
    diagnostic = list(recorded_darwin_rows([failed]))[-1]
    assert diagnostic["kind"] == "diagnostic" and "invalid json" in diagnostic["content"]

    async def read_failure():
        async with connect_host(workspace, command=(str(entry), "host"), env=env, read_only=True, request_timeout=45) as client:
            result = await client.read_structured_response(failed["turn_id"], failed["sequence"])
            assert result.keys() == {"response_validation"} and result["response_validation"]["reason"] == "invalid_json"
            _, data = await client.transcript_text_range(failed["turn_id"], failed["sequence"])
            assert data.startswith(b"The model did not produce a valid structured response")
            assert b"PRIVATE_INVALID" not in data

    asyncio.run(read_failure())


@pytest.mark.parametrize("cut", [
    "live", "one-turn", "decision", "review", "parent", "partial", "seal", "worker-failure", "failed-post-hook",
    "failed-skip-hook", "structured-decision", "archive-proposal", "archive-group", "auto-parent", "finished", "offline-finished",
    "saved-classic", "saved-next",
])
def test_recorded_darwin_launches_and_recovers_native_swarm(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    from wairu.sessions.council_archive_proposals import saved_archive_proposal
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.darwin_shared_review import read_shared_review
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline
    from wairu.sessions.swarm_usage import read_conversation_swarm_usage

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    values = {"alpha.txt": "READ-ALPHA-913", "beta.txt": "READ-BETA-438"}
    for path, value in values.items():
        (workspace / path).write_text(value + "\n")
    provider = Script()
    auto_engine = cut == "auto-parent"
    if auto_engine:
        cut = "parent"
    prompt = "Delegate the two independent checks and report the results."
    if auto_engine:
        prompt = "Analyze both data sources and create a comprehensive report with recommendations. " + prompt
    structured = cut == "structured-decision"
    if structured:
        cut = "decision"
    skipping = cut == "failed-skip-hook"
    with_hook = cut in {"failed-post-hook", "failed-skip-hook"}
    failed_worker = cut == "worker-failure" or with_hook
    finished_roster = cut in {"finished", "offline-finished"}
    saved_reply = cut in {"saved-classic", "saved-next"}
    final = "One worker failed and the other read was verified." if failed_worker else "Both delegated reads were verified."
    assignment = "Inspect the assigned file "
    worker_calls = {path: 0 for path in values}
    workers_started = Event()
    proposed = False
    verified = False
    phases = []
    grouped_archive = cut == "archive-group"
    archive = cut in {"archive-proposal", "archive-group"}
    archive_calls = []

    def answer(body):
        nonlocal proposed, verified
        messages = body["messages"]
        text = json.dumps(messages)
        names = {tool["function"]["name"] for tool in body.get("tools", [])}
        if "strategic planning agent" in text:
            phases.append("plan")
            return "1. Assign the review.\n2. Report the result."
        if archive and "council_archive_proposal" in text:
            assert "Executed read_swarm_result" in text
            if not verified:
                phases.append("observe")
            verified = True
            if "You are a reflective AI agent" in text:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {final}"
        if any(message["role"] == "user" and prompt in message["content"] for message in messages):
            expected_values = (values["beta.txt"], "Tool 'agent_swarm' reported failure") if failed_worker else values.values()
            if all(value in text for value in expected_values):
                if archive:
                    if "You are a reflective AI agent" in text:
                        return "STEP_COMPLETED: no\nPROGRESS: 0.7"
                    assert "read_swarm_result" in names
                    [admitted] = journal.streams(str(workspace), "swarm")
                    read = {"batch_id": admitted["id"], "member": 1, "generation": 1}
                    if "Historical worker read" not in text:
                        archive_calls.append("locate")
                        return "locate", "read_swarm_result", {**read, "source_cursor": "start", "read_bytes": 4096}
                    [source] = read_receipts(journal, str(workspace), admitted["id"], member=1, confirmed_for=1)
                    assert source["id"] in text
                    if grouped_archive:
                        [other] = read_receipts(journal, str(workspace), admitted["id"], member=2, confirmed_for=1)
                        if other["id"] not in text:
                            archive_calls.append("locate-second")
                            return "locate-second", "read_swarm_result", {
                                **read, "member": 2, "source_cursor": "start", "read_bytes": 4096,
                            }
                        assert "propose_council_reads" in names
                        archive_calls.append("propose-group")
                        return "propose-group", "propose_council_reads", {"reads": [
                            {**read, "read_id": source["id"], "seats": ["reader"]},
                            {**read, "member": 2, "read_id": other["id"], "seats": ["observer"]},
                        ]}
                    archive_calls.append("propose")
                    return "propose-archive", "read_swarm_result", {
                        **read, "council_read_id": source["id"], "council_seats": ["reader"],
                    }
                if not verified:
                    phases.append("observe")
                assert "Executed agent_swarm" in text and "Historical Swarm result" not in text
                assert ("The operator skipped an interrupted coordination post-tool hook" in text) == skipping
                if with_hook or finished_roster or saved_reply or cut in {"parent", "partial", "seal"}:
                    assert "agent_swarm" not in names
                verified = True
                if "You are a reflective AI agent" in text:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return f"Final Answer: {json.dumps(final) if structured else final}"
            assert not proposed and "agent_swarm" in names
            proposed = True
            phases.append("propose")
            return "delegate-checks", "agent_swarm", {
                "description": "Review the two files",
                "prompt_template": assignment + "{{item}}.",
                "items": list(values),
            }
        [path] = [path for path in values if assignment + path in text]
        assert "agent_swarm" not in names and prompt not in text
        worker_calls[path] += 1
        if failed_worker and path == "alpha.txt":
            return replacement.HttpFailure(400, {"type": "invalid_request_error", "message": "Fixture worker rejection"})
        if worker_calls[path] == 1:
            assert "read_file_lines" in names
            proposal = f"read-{path}", "read_file_lines", {"path": path, "offset": 1, "limit": 1}
            if cut in {"live", "one-turn"}:
                if all(worker_calls.values()):
                    workers_started.set()

                def await_sibling():
                    assert workers_started.wait(12)
                    return proposal

                return await_sibling
            return proposal
        assert worker_calls[path] == 2
        feedback = replacement.native_feedback(messages, f"read-{path}")
        assert values[path] in json.dumps(feedback)
        assert all(value not in text for candidate, value in values.items() if candidate != path)
        return f"Verified {values[path]}\nGOAL_COMPLETE"

    provider.answer = answer
    barrier = tmp_path / "swarm-barrier"
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if archive and "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_max_iterations = 6\nrepl_share_approvals = true\n"
                         f"[wairu.subagents]\nmax_parallel = {2 if cut in {'live', 'one-turn'} else 1}\n")
            if auto_engine:
                stream.write("[wairu.interactive]\nnext_motion = false\n")
        if with_hook:
            ran_hook = _capture_post_tool(tmp_path, workspace, profile)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        if saved_reply:
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(journal, str(workspace))
            budget = ledger.create(1_000_000_000, 256)
        entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
        options = ["--config", str(profile), "run", "--session", "darwin-swarm"]
        if auto_engine:
            entry = [str(Path(sys.executable).with_name("wairu-next"))]
            options += ["--engine", "auto"]
        else:
            options += ["--engine", "darwin", "--tui-backend", "avui"]
        if structured:
            schema = tmp_path / "answer.schema.json"
            schema.write_text('{"type":"string"}')
            options += ["--response-schema", str(schema)]
        fault = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main, next_main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    if ({skipping!r} and kind == "darwin.checkpoint" and body.get("pending_tool_hook", 0) is None
            and body.get("pending_coordination_post_hook", 0) is None):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    sequence = await append(self, command, kind, body, **kwargs)
    effect = body.get("darwin_effect") or {{}}
    proposal = (body.get("pending_native_decision") or {{}}).get("proposal", {{}})
    if ({cut!r} == "parent" and kind == "darwin.checkpoint" and effect.get("swarm") and effect["state"] == "started"
            or {cut!r} == "decision" and proposal.get("action", {{}}).get("name") == "agent_swarm"
            or {cut!r} == "partial" and kind == "member.result" and body["ordinal"] == 1
            or {finished_roster!r} and kind == "member.result" and body["ordinal"] == 2
            or {archive!r} and kind == "darwin.checkpoint" and "council_archive_proposal" in
            (body.get("pending_read_observation") or {{}}).get("result", {{}}).get("content", "")
            or {cut!r} in ("seal", "failed-post-hook") and kind == "batch.closed" and body.get("coding_result")):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = record
if {saved_reply!r}:
    save = SessionManager.save_session

    async def saved(self, session):
        await save(self, session)
        if session.messages:
            message = session.messages[-1]
            completion = message.metadata.get('llmcore_saved_completion', {{}})
            if completion.get('tool_results') and message.content.startswith({f"Verified {values['beta.txt']}"!r}):
                Path({str(barrier)!r}).touch()
                await asyncio.Event().wait()

    SessionManager.save_session = saved
(next_main if {auto_engine!r} else main)()
"""]
        live = cut in {"live", "one-turn", "worker-failure"}
        before_approval = cut in {"decision", "review"}
        with Peer([*(entry if live else fault), *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                  tmp_path / "owner.log") as peer:
            peer.terminal(b"Enter sends")
            if cut == "one-turn":
                peer.send(f"/swarm task {prompt}\r".encode())
            else:
                grant = f"/swarm on --budget {budget} --guarded-stream --route deepseek/{replacement.MODEL}" if saved_reply else "/swarm on"
                peer.send(grant.encode() + b"\r")
                peer.terminal(b"Local swarm on.")
                peer.send(prompt.encode() + b"\r")
            if cut != "decision":
                peer.terminal(b"/allow 1")
                assert not any(worker_calls.values())
                if cut != "review":
                    peer.send(b"/allow 1\r")
            if live:
                peer.terminal(final.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            elif cut == "review":
                peer.kill()
            else:
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert barrier.is_file()
                peer.kill()
        if before_approval:
            [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            view = read_shared_review(journal, str(workspace), turn["id"])["review"]
            if cut == "review":
                assert view["decision"] == "waiting" and view["coordination"]["items"] == list(values)
            else:
                assert view is None
            with Peer([*entry, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "resume.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"/allow 1")
                assert not any(worker_calls.values())
                restored = read_shared_review(journal, str(workspace), turn["id"])["review"]
                assert restored["tool"] == "agent_swarm" and restored["coordination"]["items"] == list(values)
                if view is not None:
                    assert restored == view
                peer.send(b"/allow 1\r")
                peer.terminal(final.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        elif archive:
            with pytest.raises(ValueError, match="No settled"):
                saved_archive_proposal(journal, str(workspace), "darwin-swarm")
            (workspace / "alpha.txt").write_text("Changed after the proposal.\n")
            with Peer([*entry, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "resume-archive.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(final.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert archive_calls == (["locate", "locate-second", "propose-group"] if grouped_archive else ["locate", "propose"])
            [batch] = journal.streams(str(workspace), "swarm")
            [source] = read_receipts(journal, str(workspace), batch["id"], member=1, confirmed_for=1)
            reference, selectors = saved_archive_proposal(journal, str(workspace), "darwin-swarm")
            expected = [f"reader={batch['id']}/{source['id']}"]
            if grouped_archive:
                [other] = read_receipts(journal, str(workspace), batch["id"], member=2, confirmed_for=1)
                expected.append(f"observer={batch['id']}/{other['id']}")
            assert selectors == expected
            assert saved_archive_proposal(journal, str(workspace), "darwin-swarm", reference) == (reference, selectors)
            with pytest.raises(ValueError, match="No settled"):
                saved_archive_proposal(journal, str(workspace), "different-conversation", reference)
        elif not live:
            expected = {"parent": [0, 0], "partial": [2, 0], "seal": [2, 2],
                        "finished": [2, 2], "offline-finished": [2, 2], "saved-classic": [2, 2], "saved-next": [2, 2]}
            if with_hook:
                assert ran_hook.exists() is skipping
                assert worker_calls["alpha.txt"] >= 1 and worker_calls["beta.txt"] == 2
                settled_requests = dict(worker_calls)
            else:
                assert list(worker_calls.values()) == expected[cut]
            with journal.transaction() as db:
                [row] = db.execute(
                    """SELECT json_extract(body, '$.darwin_effect.swarm.batch') AS batch
                       FROM events WHERE kind='darwin.checkpoint'
                         AND json_extract(body, '$.darwin_effect.state')='started'
                         AND json_extract(body, '$.darwin_effect.swarm.batch') IS NOT NULL""",
                ).fetchall()
            batch = row["batch"]
            reopen = [*entry, *options]
            if saved_reply:
                roster = read_swarm(journal, str(workspace), batch)
                assert roster["generation"] == 1 and not roster.get("coding_result_sealed")
                assert [row["state"] for row in roster["members"]] == ["completed", "started"]
                charges = ledger.status(budget, attempts=True)["attempts"]
                assert len(charges) == 4 and all(row["state"] == "settled" for row in charges)
                launcher = "wairu" if cut == "saved-classic" else "wairu-next"
                reopen = [str(Path(sys.executable).with_name(launcher)), *options[:-2]]
                if cut == "saved-classic":
                    reopen += ["--no-tui"]
            if finished_roster:
                reports = json.loads(invoke(workspace, env, profile, "swarm", "recovery", batch).stdout)
                [offer] = reports["choices"]
                assert offer["action"] == "settle_parent" and offer["members"] == []
                assert not read_swarm(journal, str(workspace), batch).get("coding_result_sealed")
                assert len(phases) == 2 and sum(worker_calls.values()) == 4
                if cut == "offline-finished":
                    saved_profile = profile.read_text()
                    profile.write_text(saved_profile.replace(f'api_key="{replacement.KEY}"', 'api_key=""'))
                    sessions_unavailable = [sys.executable, "-B", "-c", """
from llmcore import LLMCore
from wairu.cli.main import main

async def unavailable(*args, **kwargs):
    raise AssertionError("The finished roster must seal without a session or provider client")

LLMCore.create = unavailable
main()
"""]
                    settle_args = shlex.split(offer["command"])[1:]
                    for _ in range(2):
                        result = invoke(workspace, env, profile, *settle_args, cli=sessions_unavailable)
                        assert result.returncode == 0, result.stderr
                        published = json.loads(result.stdout)
                        assert published["coding_result_sealed"] and published["state"] == "completed"
                        assert published["through_seq"] == reports["through_seq"] + 1
                        assert len(phases) == 2 and sum(worker_calls.values()) == 4
                    profile.write_text(saved_profile)
                    reopen = [str(Path(sys.executable).with_name("wairu-next")), *options]
                else:
                    reopen = [str(Path(sys.executable).with_name("wairu")), *options[:-2], "--no-tui"]
            with Peer(reopen, env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "resume.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [darwin-swarm]>" if cut in {"finished", "saved-classic"} else b"Enter sends")
                if cut == "offline-finished":
                    peer.send(b"\x1bv")
                    peer.terminal(b"FAROL")
                if cut in {"parent", "partial"}:
                    peer.send(b"/recovery\r")
                    peer.terminal(f"Swarm batch {batch}".encode())
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"has no sealed result")
                    assert list(worker_calls.values()) == expected[cut]
                    if auto_engine:
                        peer.send(b"/swarm recover different-batch\r")
                        peer.terminal(b"This Swarm is not pending in the recorded Darwin turn.")
                        assert not any(worker_calls.values())
                    generation = " --generation 1" if cut == "partial" else ""
                    peer.send(f"/swarm recover {batch}{generation}\r".encode())
                    peer.terminal(values["beta.txt"].encode())
                if cut == "saved-next":
                    peer.send(b"/resume-turn")
                    peer.send(b"\x1bv")
                    peer.terminal(b"FAROL")
                    peer.send(b"\r")
                else:
                    peer.send(b"/resume-turn\r")
                if skipping:
                    peer.terminal(b"hook for agent_swarm has an unknown outcome")
                    status = _recorded_darwin_status(workspace, env, profile)
                    assert status["skippable_post_tool_hook"]["tool"] == "agent_swarm"
                    cursor = f"{status['turn_id'][:8]}/{status['through_seq']}"
                    peer.send(f"/recovery skip-hook {cursor} --resume\r".encode())
                assert peer.terminal(final.encode(), b"/allow 1") == final.encode()
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

    assert not provider.failures and proposed and verified
    assert phases == ["plan", "propose", "observe"]
    with journal.transaction() as db:
        [batch] = db.execute("SELECT id FROM streams WHERE category='swarm'").fetchall()
    batch_id = batch["id"]
    roster = read_swarm(journal, str(workspace), batch_id)
    assert roster["coding_result_sealed"]
    assert [row["state"] for row in roster["members"]] == ["failed" if failed_worker else "completed", "completed"]
    if saved_reply:
        assert roster["generation"] == 1 and list(worker_calls.values()) == [2, 2]
        assert ledger.status(budget, attempts=True)["attempts"] == charges
    if finished_roster:
        assert roster["generation"] == 1 and list(worker_calls.values()) == [2, 2]
        seals = [row for row in journal.replay(str(workspace), "swarm", batch_id) if row["kind"] == "batch.closed"]
        [seal] = seals
        assert seal["body"]["coding_result"]["generation"] == 1
        if cut == "offline-finished":
            assert seal["body"]["parent_sealed_from"] == reports["through_seq"]
    parent = inspect_swarm_timeline(journal, str(workspace), batch_id)["parent"]
    assert parent["kind"] == "darwin"
    recording = find_darwin_recording(parent["turn_id"], include_interactive=True, journal=journal, workspace=str(workspace))
    recording.load()
    assert recording.completed["response"] == (json.dumps(final) if structured else final)
    if structured:
        assert recording.completed["structured_response"] == final
        assert recording.completed["response_validation"]["status"] == "valid"
        assert recording.binds_coordination_at_dispatch
    assert recording.extra.get("pending_coordination_observation") is None
    assert recording.extra.get("pending_coordination_post_hook") is None
    assert recording.native_effects[parent["effect"]]["swarm_id"] == batch_id
    assert recording.native_effects[parent["effect"]]["state"] == ("failed" if failed_worker else "succeeded")
    usage = read_conversation_swarm_usage(journal, str(workspace), recording.writer.parent)
    assert usage["batches"] == 1
    exact_usage = read_conversation_swarm_usage(
        journal, str(workspace), recording.writer.parent, turn_id=recording.writer.id,
    )
    assert exact_usage["roots"] == [batch_id]
    assert exact_usage["usage_samples"] == usage["usage_samples"]
    if failed_worker:
        assert worker_calls["alpha.txt"] >= 1 and worker_calls["beta.txt"] == 2
    else:
        assert list(worker_calls.values()) == [2, 2] and usage["usage_samples"] == 4
    if with_hook:
        assert worker_calls == settled_requests
        [payload] = [json.loads(line) for line in ran_hook.read_text().splitlines()]
        assert payload["tool"] == "agent_swarm" and payload["success"] is False and payload["risk"] == "high"
        assert values["beta.txt"] in payload["result"]
    if skipping:
        assert recording.status()["last_skipped_post_tool_hook"]["effect"] == parent["effect"]


@pytest.mark.parametrize("cut", [
    "live", "review", "deny", "parent", "seat", "memo", "automatic-memo",
    "before-post-hook", "during-post-hook", "post-hook", "skip-hook-repl", "skip-hook-cli", "auto-parent",
])
def test_recorded_darwin_consults_a_private_council(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.darwin_shared_review import decide_shared_review, read_shared_review
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import BudgetLedger

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    auto_engine = cut == "auto-parent"
    if auto_engine:
        cut = "parent"
    seats = ("council-analyst", "council-reviewer")
    reviewed = set()
    prompt = "Use private Council advice to decide how to store the recovery journal."
    if auto_engine:
        prompt = "Analyze the storage alternatives and create a comprehensive report with recommendations. " + prompt
    question = "Which journal format tolerates interrupted writes?"
    recommendation = "Stable transactional writes."
    final = "The verified Council recommends SQLite."
    denied_final = "The Council consultation was denied."
    close_prompt = "Confirm that the private Council tool is closed."
    issued = False
    delivered = False
    phases = []
    automatic = cut == "automatic-memo"
    skipping = cut in {"skip-hook-repl", "skip-hook-cli"}
    interrupted_hook = skipping or cut == "during-post-hook"
    with_hook = interrupted_hook or cut in {"before-post-hook", "post-hook"}

    def answer(body):
        nonlocal issued, delivered
        messages = json.dumps(body["messages"])
        if body["model"] in seats:
            assert question in messages and prompt not in messages
            assert body["model"] not in reviewed
            reviewed.add(body["model"])
            return json.dumps({"choice": "SQLite", "rationale": recommendation,
                               "strongest_objection": "A new dependency.", "verification": "Test rollback."})
        if "strategic planning agent" in messages:
            if close_prompt not in messages:
                phases.append("plan")
            return "1. Inspect the admitted advice.\n2. Report the result."
        names = {tool["function"]["name"] for tool in body.get("tools", [])}
        if close_prompt in messages:
            assert "agent_council" not in names and final in messages
            return "Final Answer: The private Council tool is closed."
        if cut == "deny" and issued:
            assert not reviewed
            assert "denied" in messages.lower()
            if "You are a reflective AI agent" in messages:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {denied_final}"
        if recommendation in messages:
            if not delivered:
                phases.append("observe")
            assert "Executed agent_council" in messages and "Historical private Council result" not in messages
            assert ("The operator skipped an interrupted coordination post-tool hook" in messages) == skipping
            if cut not in {"live", "review"}:
                assert "agent_council" not in names
            delivered = True
            if "You are a reflective AI agent" in messages:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {final}"
        assert not issued and "agent_council" in names
        issued = True
        phases.append("propose")
        return "consult-storage", "agent_council", {"question": question, "options": ["SQLite", "JSON"]}

    provider.answer = answer
    offline_decision = cut in {"review", "deny"}
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000, 256)
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for model in seats:
            (cards / "deepseek" / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as stream:
            stream.write(f"""repl_record_turns = true
repl_max_iterations = 6
repl_share_approvals = {str(offline_decision).lower()}
[model_cards]
user_cards_path = {json.dumps(str(cards))}
[wairu.council]
max_output_tokens = 256
[wairu.council.presets.recovery]
revision = 1
order = "fixed"
seats = ["analyst=deepseek:{seats[0]}", "reviewer=deepseek:{seats[1]}"]
""")
            if auto_engine:
                stream.write("[wairu.interactive]\nnext_motion = false\n")
        entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
        options = ["--config", str(profile), "run", "--session", "private-darwin-council"]
        if auto_engine:
            entry = [str(Path(sys.executable).with_name("wairu-next"))]
            options += ["--engine", "auto"]
        else:
            options += ["--engine", "darwin", "--tui-backend", "avui"]
        if with_hook:
            ran_hook = _capture_post_tool(tmp_path, workspace, profile)
        barrier = tmp_path / "council-barrier"
        recovered_barrier = tmp_path / "council-recovered-barrier"
        instrumented = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main, next_main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    settles_hook = (kind == "darwin.checkpoint" and body.get("pending_tool_hook", 0) is None
                    and body.get("pending_coordination_post_hook", 0) is None)
    if {interrupted_hook!r} and settles_hook:
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    sequence = await append(self, command, kind, body, **kwargs)
    if ({cut!r} == "before-post-hook" and kind == "darwin.checkpoint"
            and body.get("darwin_recovered_effects") and body.get("darwin_effect", 0) is None):
        Path({str(recovered_barrier)!r}).touch()
        await asyncio.Event().wait()
    effect = body.get("darwin_effect") or {{}}
    if ({cut!r} == "parent" and kind == "darwin.checkpoint" and effect.get("private_council")
            and effect["state"] == "started"
            or {cut!r} == "seat" and kind == "seat.returned"
            or {cut!r} in ("memo", "automatic-memo", "before-post-hook") and kind == "council.closed"
            or {cut!r} == "post-hook" and settles_hook):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = record
(next_main if {auto_engine!r} else main)()
"""]
        with Peer([*(instrumented if cut != "live" else entry), *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                  tmp_path / "owner.log") as peer:
            peer.terminal(b"Enter sends")
            grant = f"/council tool on recovery --budget {budget}" + (" --automatic" if automatic else "")
            peer.send((grant + "\r").encode())
            peer.terminal(b"Private Council tool enabled")
            peer.send(prompt.encode() + b"\r")
            if not automatic:
                peer.terminal(b"/allow 1")
                assert reviewed == set()
            if offline_decision:
                peer.kill()
            elif not automatic:
                peer.send(b"/allow 1\r")
            if cut not in {"live", "review", "deny"}:
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert barrier.is_file()
                if with_hook:
                    assert ran_hook.exists() is (cut != "before-post-hook")
                if cut == "skip-hook-cli":
                    status = _recorded_darwin_status(workspace, env, profile)
                    refused = invoke(workspace, env, profile, "turn", "skip-hook", status["turn_id"],
                                     "--at", str(status["through_seq"]))
                    assert refused.returncode != 0 and "coordinator" in refused.stderr.lower()
                peer.kill()
            elif cut == "live":
                peer.terminal(final.encode())
                [recorded] = journal.streams(str(workspace), "darwin-interactive")
                calls = len(provider.requests)
                peer.send(f"/usage turn {recorded['id']}\r".encode())
                peer.terminal(b"Turn council")
                assert len(provider.requests) == calls
                peer.send(b"/council tool off\r")
                peer.terminal(b"Private Council tool disabled")
                peer.send(close_prompt.encode() + b"\r")
                peer.terminal(b"The private Council tool is closed.")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        if offline_decision:
            [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            wait = read_shared_review(journal, str(workspace), turn["id"])["review"]
            assert wait["decision"] == "waiting" and wait["coordination"]["question"] == question
            assert wait["coordination"]["budget"] == budget
            receipt = decide_shared_review(journal, str(workspace), turn["id"], wait["review_id"], cut == "review")
            assert receipt["approved"] is (cut == "review") and not reviewed
            ending = denied_final if cut == "deny" else final
            with Peer([*entry, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "resume.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                assert peer.terminal(ending.encode(), b"/allow 1") == ending.encode()
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        elif cut != "live":
            expected_seats = set() if cut == "parent" else {seats[0]} if cut == "seat" else set(seats)
            assert not delivered and reviewed == expected_seats
            with journal.transaction() as db:
                [saved] = db.execute(
                    """SELECT json_extract(body, '$.darwin_effect.private_council.child') AS child
                       FROM events WHERE kind='darwin.checkpoint'
                         AND json_extract(body, '$.darwin_effect.state')='started'
                         AND json_extract(body, '$.darwin_effect.private_council.child') IS NOT NULL""",
                ).fetchall()
            child = saved["child"]
            if cut == "before-post-hook":
                status = _recorded_darwin_status(workspace, env, profile)
                refused = invoke(workspace, env, profile, "turn", "skip-hook", status["turn_id"],
                                 "--at", str(status["through_seq"]))
                assert refused.returncode != 0 and "no interrupted" in refused.stderr
                request_count = len(provider.requests)
                with Peer([*instrumented, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                          tmp_path / "first-resume.log") as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(b"/resume-turn\r")
                    while not recovered_barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                        time.sleep(0.025)
                    assert recovered_barrier.is_file()
                    peer.kill()
                assert not ran_hook.exists()
                assert len(provider.requests) == request_count
            with Peer([*entry, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "resume.log") as peer:
                peer.terminal(b"Enter sends")
                if cut in {"parent", "seat"}:
                    peer.send(b"/recovery\r")
                    peer.terminal(f"Private Council {child}".encode())
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"has no authorized sealed result")
                    assert reviewed == expected_seats
                    peer.send(f"/council resume {child}\r".encode())
                    peer.terminal(b"Recommendation")
                    assert reviewed == set(seats)
                request_count = len(provider.requests)
                peer.send(b"/resume-turn\r")
                if interrupted_hook:
                    peer.terminal(b"hook for agent_council has an unknown outcome")
                    assert len(provider.requests) == request_count
                if skipping:
                    status = _recorded_darwin_status(workspace, env, profile)
                    reviewed_at = status["through_seq"]
                    turn_id = status["turn_id"]
                    cursor = f"{turn_id[:8]}/{reviewed_at}"
                    assert status["skippable_post_tool_hook"]["tool"] == "agent_council"
                    peer.send(b"/recovery\r")
                    peer.terminal(f"/recovery skip-hook {cursor}".encode())
                    if cut == "skip-hook-cli":
                        def skip(at):
                            return invoke(workspace, env, profile, "turn", "skip-hook", turn_id, "--at", str(at))

                        refused = skip(reviewed_at - 1)
                        assert refused.returncode != 0 and "Recorded turn changed" in refused.stderr
                        first = skip(reviewed_at)
                        assert first.returncode == 0, first.stderr
                        receipt = json.loads(first.stdout)
                        assert receipt["reviewed_at"] == reviewed_at and receipt["sequence"] == reviewed_at + 1
                        assert receipt["state"] == "skipped" and receipt["outcome"] == "unknown"
                        assert json.loads(skip(reviewed_at).stdout) == receipt
                        assert len(provider.requests) == request_count
                        peer.send(b"/resume-turn\r")
                    else:
                        peer.send(f"/recovery skip-hook {cursor} --resume\r".encode())
                if cut != "during-post-hook":
                    assert peer.terminal(final.encode(), b"/allow 1") == final.encode()
                if cut == "skip-hook-cli":
                    assert json.loads(skip(reviewed_at).stdout) == receipt
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

    assert not provider.failures and issued
    if cut == "deny":
        assert not reviewed and not delivered
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM streams WHERE category='council'").fetchone()[0] == 0
        return
    assert reviewed == set(seats)
    if with_hook:
        [payload] = [json.loads(line) for line in ran_hook.read_text().splitlines()]
        assert payload["tool"] == "agent_council" and payload["success"] is True and payload["risk"] == "high"
        assert recommendation in payload["result"]
    with journal.transaction() as db:
        [council] = db.execute("SELECT id, parent FROM streams WHERE category='council'").fetchall()
        opened, *_, closed = list(journal.replay_in(db, str(workspace), "council", council["id"]))
    effect = opened["body"]["private_council"]
    assert effect["child"] == council["id"] and council["parent"] == f"session/{effect['parent']}"
    assert closed["body"]["private_delivery"] == "authorized"
    attempts = ledger.status(budget, attempts=True, owner_prefix=f"council/{council['id']}/")["attempts"]
    assert [attempt["state"] for attempt in attempts] == ["settled", "settled"]
    parent = find_darwin_recording(effect["turn"], include_interactive=True, journal=journal, workspace=str(workspace))
    parent.load()
    if cut == "during-post-hook":
        assert not delivered and phases == ["plan", "propose"]
        assert parent.pending and parent.extra["pending_tool_hook"] == {"phase": "post_tool", "tool": "agent_council"}
        return
    assert delivered and phases == ["plan", "propose", "observe"]
    assert parent.completed["response"] == final
    assert parent.extra.get("pending_coordination_observation") is None
    assert parent.extra.get("pending_coordination_post_hook") is None
    assert parent.native_effects[effect["invocation"]]["state"] == "succeeded"
    assert parent.native_effects[effect["invocation"]]["council_id"] == council["id"]
    if cut == "live":
        calls = len(provider.requests)
        usage = json.loads(invoke(workspace, env, profile, "turn", "usage", parent.writer.id, "--json").stdout)
        assert usage["council"]["council_ids"] == [council["id"]] and usage["council"]["usage_samples"] == 2
        [other] = [row["id"] for row in journal.streams(str(workspace), "darwin-interactive") if row["id"] != parent.writer.id]
        unrelated = json.loads(invoke(workspace, env, profile, "turn", "usage", other, "--json").stdout)
        assert "council" not in unrelated and len(provider.requests) == calls
    if automatic:
        assert parent.opening["private_council_scope"]["automatic"] is True
        assert not any(row["body"].get("pending_approval") for row in journal.events(
            str(workspace), parent.writer.category, parent.writer.id, after=0,
        ))
    if with_hook:
        watched = invoke(workspace, env, profile, "turn", "watch", effect["turn"], "--once", "--json")
        assert watched.returncode == 0, watched.stderr
        events = [event for line in watched.stdout.splitlines() for event in json.loads(line).get("events", ())]
        [observed] = [event for event in events if event["type"] == "darwin.observation_committed"]
        assert observed == {"type": "darwin.observation_committed", "effect": effect["invocation"],
                            "tool": "agent_council", "iteration": 1}
        assert [event["type"] for event in events if event.get("phase") == "post_tool"] == [
            "darwin.hook_started", "darwin.hook_skipped" if skipping else "darwin.hook_settled",
        ]
    if skipping:
        [skipped] = parent.skipped_post_tool_hooks.values()
        assert skipped["effect"] == effect["invocation"] and skipped["reviewed_at"] == reviewed_at
        assert parent.status()["last_skipped_post_tool_hook"] == skipped
        [frame] = [event for event in events if event["type"] == "darwin.hook_skipped"]
        assert frame["effect"] == effect["invocation"] and frame["outcome"] == "unknown"
        timeline = invoke(workspace, env, profile, "trace", "timeline", "--turn", effect["turn"], "--tree")
        assert timeline.returncode == 0, timeline.stderr
        assert f"Journal #{skipped['sequence']} · Post-tool hook skipped · agent_council · unknown" in timeline.stdout


_CUT_CONTROL_REPLY = """\
import json
import os
import sys
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

method = sys.argv.pop(1)
reply = HostConnection.reply
def cut_after_commit(self, frame):
    result = reply(self, frame)
    if json.loads(frame).get('method') == method and 'result' in json.loads(result):
        os._exit(72)
    return result

HostConnection.reply = cut_after_commit
main()
"""


@pytest.mark.parametrize("mode", ["owner-only", "lost-companion-reply", "mixed-lost-companion-reply"])
def test_avui_steers_a_recorded_darwin_turn_without_changing_its_approval(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.turn_steering import steering_receipts

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    shared, mixed = mode != "owner-only", mode.startswith("mixed")
    entry = str(Path(sys.executable).with_name("wairu"))
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("BEFORE\n")
    provider = Script()
    first, second = b"Explain the saved edit", b"Mention the verification scope"

    def answer(body):
        messages = json.dumps(body["messages"]).encode()
        if b"strategic planning agent" in messages:
            return "1. Apply the approved fixture edit.\n2. Report its outcome."
        if len(provider.requests) == 2:
            assert first not in messages and second not in messages
            return "native-edit", "patch_file", {"path": source.name, "old_string": "BEFORE", "new_string": "AFTER"}
        if b"You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        assert first in messages and (second in messages) == shared
        if shared:
            assert messages.index(first) < messages.index(second)
        assert source.read_text() == "AFTER\n"
        return "Final Answer: The steered edit settled."

    provider.answer = answer
    socket_path = tmp_path / "host.sock"

    async def feed(listener, turn):
        async with ready_socket(listener, socket_path, workspace) as client:
            return await client.darwin_activity(turn)

    async def controls(listener, anchor, through=None):
        async with ready_socket(listener, socket_path, workspace) as client:
            pages = [page async for page in client.conversation_pages(
                anchor, through_position=through, include_darwin=True, include_controls=True,
            )]
            return pages[-1]["controls"]

    with replacement.serve(provider) as endpoint, ExitStack() as resources:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_share_approvals = true\n"
                           f"repl_shared_steering = {str(shared).lower()}\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if mixed:
            from tests.unit.test_session_history import add_turn

            anchor = add_turn(journal, "steering-owner", "Earlier Lite task.", "Earlier Lite answer.", workspace=str(workspace))
        command = [entry, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "steering-owner"]
        launcher = (sys.executable, "-B", "-c", _CUT_CONTROL_REPLY, "turn.steer", "host") if shared else (entry, "host")
        host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=launcher, env=env))
        owner = resources.enter_context(Peer(command, env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "owner.log"))
        owner.terminal(b"Enter sends")
        owner.send(b"Apply the exact fixture edit and report its outcome.\r")
        owner.terminal(b"/allow 1")
        [row] = [item for item in json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                 if item.get("engine") == "darwin"]
        turn = row["id"]
        original = asyncio.run(feed(host, turn))
        assert original["steering_enabled"] is shared and original["review"]
        owner.send(first + b"\x13\x13")
        owner.terminal(b"Steering queued for the next model step")
        [owner_receipt] = steering_receipts(journal, str(workspace), turn)
        assert owner_receipt["state"] == "queued"

        attach = [entry, "turn", "attach", anchor if mixed else turn, "--socket", str(socket_path)]
        if mixed:
            attach.extend(("--conversation", "--include-darwin"))
            assert asyncio.run(controls(host, anchor, through=1)) is None
            assert asyncio.run(controls(host, anchor)) == {
                "turn_id": turn, "engine": "darwin", "steering_at": original["through_seq"], "interrupt": None,
            }
        viewer_env = {**env, "XDG_DATA_HOME": str(tmp_path / "viewer-data")}
        viewer = resources.enter_context(Peer(
            attach, viewer_env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "viewer.log", screen=mixed,
        ))
        if shared:
            viewer.terminal(b"Ctrl+S steer")
            viewer.send(b"/steer " + second + b"\r")
            assert host.wait(timeout=10) == 72
            viewer.terminal(b"reply unavailable. Retry the unchanged correction")
            queued = steering_receipts(journal, str(workspace), turn)
            assert len(queued) == 2 and [row["state"] for row in queued] == ["queued", "queued"]
            readonly = ("--read-only",) if mixed else ()
            host = resources.enter_context(local_host(
                workspace, env["HOME"], socket_path, *readonly, command=(entry, "host"), env=env,
            ))
            if mixed:
                viewer.visible("Mixed transcript connected", "retry the unchanged correction")
            else:
                viewer.terminal(b"Ctrl+S steer")
            viewer.send(b"\r")
            viewer.terminal(b"queued for the next model step")
            assert steering_receipts(journal, str(workspace), turn) == queued
        else:
            viewer.terminal(b"Approval waiting")
            viewer.send(b"/steer " + second + b"\r")
            viewer.terminal(b"This Darwin turn cannot accept steering now")
            assert steering_receipts(journal, str(workspace), turn) == [owner_receipt]

        unchanged = asyncio.run(feed(host, turn))
        assert (unchanged["through_seq"], unchanged["review"]) == (original["through_seq"], original["review"])
        assert source.read_text() == "BEFORE\n" and len(provider.requests) == 2
        owner.send(b"/allow 1\r")
        for terminal in (owner, viewer):
            terminal.terminal(b"Steer \xc2\xb7 " + first)
            if shared:
                terminal.terminal(b"Steer \xc2\xb7 " + second)
            terminal.terminal(b"The steered edit settled.")
        receipts = steering_receipts(journal, str(workspace), turn)
        assert [row["state"] for row in receipts] == ["delivered"] * (2 if shared else 1)
        assert len({row["attempt_seq"] for row in receipts}) == 1
        events = json.loads(invoke(workspace, env, profile, "turn", "show", turn, "--events").stdout)
        [decision] = [event for event in events if event["kind"] == "darwin.review.decided"]
        assert decision["body"]["approved"] is True
        assert source.read_text() == "AFTER\n" and not provider.failures
        assert not (Path(viewer_env["XDG_DATA_HOME"]) / "wairu" / "journal").exists()


@pytest.mark.parametrize("engine", ["darwin", "lite"])
def test_mixed_companion_prompt_preserves_admission_and_prior_dialogue(tmp_path, monkeypatch, engine):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from wairu.host.protocol import HostError
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.turn_submissions import next_submission, submission_digest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    endpoint = tmp_path / "host.sock"
    prior, prompt = "Earlier answer used by the next engine.", "/literal attached companion task."
    answer = "The owner completed the companion task."
    provider = Script()

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Read the conversation.\n2. Give the answer."
        if prompt in messages:
            assert prior in messages
            return f"Final Answer: {answer}" if engine == "darwin" else answer
        assert "Establish the earlier result." in messages
        return f"Final Answer: {prior}"

    provider.answer = reply
    entry = str(Path(sys.executable).with_name("wairu"))
    cut = """\
import os
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def stop(self, command, kind, body, **kwargs):
    if kind == "darwin.opened" and body.get("submission_id"):
        if os.environ["WAIRU_FIXTURE_ADMISSION_CUT"] == "before":
            os._exit(73)
        await record(self, command, kind, body, **kwargs)
        os._exit(74)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = stop
main()
"""
    with replacement.serve(provider) as address, ExitStack() as stack:
        env, profile = profile_for(tmp_path, address)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text().replace(
            'tool_loop="coding"', 'tool_loop="coding"\naccept_attached_prompts=true',
        ) + "repl_record_turns=true\n")
        args = ["--config", str(profile), "run", "--session", "mixed-inbox", "--tui-backend", "avui"]
        with Peer([entry, *args, "--engine", "darwin"], env, workspace, 85, tmp_path / "prior.log", screen=True) as owner:
            owner.visible("Enter sends")
            owner.send(b"Establish the earlier result.\r")
            owner.visible(prior)
            owner.send(b"/quit\r")
            assert owner.process.wait(timeout=10) == 0

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [previous] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        anchor = previous["id"]
        host = stack.enter_context(local_host(
            workspace, env["HOME"], endpoint, env=env,
            command=(sys.executable, "-B", "-c", _CUT_CONTROL_REPLY, "turn.submit", "host"),
        ))
        viewer_env = {**env, "XDG_DATA_HOME": str(tmp_path / "viewer-data")}
        attach = [entry, "turn", "attach", anchor, "--socket", str(endpoint), "--conversation", "--include-darwin"]

        async def receipt(*, digest=None):
            async with ready_socket(host, endpoint, workspace, request_timeout=5) as client:
                return await client.turn_submission(anchor, submission.command_id, include_darwin=True, digest=digest)

        async def committed_answer():
            async with ready_socket(host, endpoint, workspace, request_timeout=5) as client, asyncio.timeout(20):
                while True:
                    async for page in client.conversation_pages(anchor, include_darwin=True):
                        for row in page["records"]:
                            if row["turn_id"] == submission.turn_id and row["kind"] == "turn.closed":
                                return row["text"]
                    await asyncio.sleep(0.05)

        with Peer(attach, viewer_env, workspace, 90, tmp_path / "attach.log", screen=True) as viewer:
            viewer.visible("Enter sends", prior)
            viewer.send(("/send " + prompt + "\r").encode())
            assert host.wait(timeout=10) == 72
            viewer.visible("Prompt reply unavailable")
            submission = next_submission(journal, str(workspace), "mixed-inbox", engine=engine)
            assert submission is not None and submission.include_darwin and submission.text == prompt
            host = stack.enter_context(local_host(workspace, env["HOME"], endpoint, "--read-only", env=env))
            digest = submission_digest(submission.at, prompt, include_darwin=True)
            assert asyncio.run(receipt(digest=digest))["state"] == "queued"
            with pytest.raises(HostError) as wrong:
                asyncio.run(receipt(digest=submission_digest(submission.at, "Different prompt.", include_darwin=True)))
            assert wrong.value.error["code"] == "conflict"
            viewer.visible("Mixed transcript connected", "retry the unchanged prompt")
            viewer.send(b"\r")
            viewer.visible("Prompt queued")
            viewer.send(b"\x11")
            assert viewer.process.wait(timeout=10) == 0

        if engine == "darwin":
            for boundary, exit_code, state in (("before", 73, "queued"), ("after", 74, "admitted")):
                with Peer(
                    [sys.executable, "-B", "-c", cut, *args, "--engine", "darwin"],
                    {**env, "WAIRU_FIXTURE_ADMISSION_CUT": boundary}, workspace, 90, tmp_path / f"{boundary}.log",
                ) as owner:
                    assert owner.process.wait(timeout=60) == exit_code
                    assert asyncio.run(receipt())["state"] == state
                    assert len(provider.requests) == 2
        flags = ["--engine", engine, *(["--record-turns"] if engine == "lite" else [])]
        with Peer([entry, *args, *flags], env, workspace, 90, tmp_path / "finishing.log", screen=True) as owner:
            owner.visible("Enter sends")
            if engine == "darwin":
                owner.send(b"/resume-turn\r")
            owner.visible(answer)
            assert asyncio.run(committed_answer()) == answer
            if engine == "lite":
                owner.send(f"/usage compare {anchor[:12]}".encode())
                owner.terminal(f"{anchor} · Recorded Darwin conversation turn".encode())
                owner.send(f"\t {submission.turn_id}\r".encode())
                owner.terminal(b"Provider total tokens")
                owner.send(b"/usage history --limit 1\r")
                owner.terminal(b"Newest closed turns first")
                owner.send(b"/usage session\r")
                owner.terminal(b"Recorded turns by engine", "1 Lite · 1 Darwin".encode())
                owner.terminal(b"75 tokens")
                assert len(provider.requests) == 3
            owner.send(b"/quit\r")
            assert owner.process.wait(timeout=10) == 0
        final = asyncio.run(receipt(digest=digest))
        assert final["state"] == "admitted" and final["turn_id"] == submission.turn_id
        if engine == "lite":
            async def shared_usage():
                async with ready_socket(host, endpoint, workspace, request_timeout=5) as client:
                    return await client.read_conversation_usage(anchor), await client.read_conversation_usage(submission.turn_id)

            from_darwin, from_lite = asyncio.run(shared_usage())
            assert from_darwin == from_lite and from_darwin["turns_by_engine"] == {"darwin": 1, "lite": 1}
            assert from_darwin["model_requests"] == {"settled": 3}
            assert from_darwin["model_steps"]["total_tokens"] == 75
        with journal.transaction() as db:
            opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (submission.turn_id,)).fetchone()[0]
            assert json.loads(opening)["submission_id"] == submission.command_id
            assert db.execute("SELECT text FROM coding_turn_submissions WHERE turn_id=?", (submission.turn_id,)).fetchone()[0] is None
        assert len(provider.requests) == (4 if engine == "darwin" else 3) and not provider.failures
        assert not (Path(viewer_env["XDG_DATA_HOME"]) / "wairu/journal").exists()


@pytest.mark.parametrize("boundary", [
    "post-image", "observe-edit", "observe-settled-edit", "observe-after-post-hook", "observe-skip-post-hook",
    "observe-before-post-hook",
    "observe-corrected-edit", "observe-write-file", "observe-partial-edit", "changed-after-write", "pre-tool-hook",
])
def test_avui_recovers_a_darwin_patch_after_the_write_before_receipt(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    instructions = workspace / "AGENTS.md"
    instructions.write_text("Keep LITERAL_ORIGINAL_SCOPE in the active guidance.\n")
    file = workspace / "candidate.txt"
    file.write_text("BEFORE\n")
    observe_edit = boundary.startswith("observe-")
    corrected = boundary == "observe-corrected-edit"
    skip_hook = boundary == "observe-skip-post-hook"
    due_hook = boundary == "observe-before-post-hook"
    post_hook = skip_hook or due_hook or boundary == "observe-after-post-hook"
    partial_edit = boundary == "observe-partial-edit"
    native_tool = "edit_file" if partial_edit else "write_file" if boundary == "observe-write-file" else "patch_file"
    native_settled = post_hook or boundary in {"observe-settled-edit", "observe-partial-edit"}
    barrier = tmp_path / "native-write"
    ledger = tmp_path / "checks"
    guard_ledger = tmp_path / "pre-tool"
    post_ledger = tmp_path / "post-tool"
    hook_input = tmp_path / "patch-hook-input"
    post = tmp_path / "post.py"
    post.write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "name = os.environ['WAIRU_TOOL_NAME']\n"
        f"with Path({str(post_ledger)!r}).open('a') as log: print(name, file=log)\n"
        f"if name == 'patch_file': Path({str(hook_input)!r}).write_text(sys.stdin.read())\n"
    )
    guard = tmp_path / "guard.py"
    guard.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        f"with Path({str(guard_ledger)!r}).open('a') as log: print(os.environ['WAIRU_TOOL_NAME'], file=log)\n"
        + (f"if os.environ['WAIRU_TOOL_NAME'] == 'patch_file':\n    Path({str(barrier)!r}).touch()\n    time.sleep(12)\n"
           if boundary == "pre-tool-hook" else "")
    )
    (tmp_path / "verify.py").write_text(
        "from pathlib import Path\n"
        "assert Path('candidate.txt').read_text() == 'AFTER\\n'\n"
        f"with Path({str(ledger)!r}).open('a') as log: print('verified', file=log)\n"
    )
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
from wairu.sessions.darwin_recording import DarwinRecording

settle = DarwinEffectCheckpoint.settle
checkpoint = DarwinRecording.checkpoint
boundary = {boundary!r}
tool = {native_tool!r}
settled = {native_settled!r}
post_hook = {post_hook!r}
skip_hook = {skip_hook!r}
due_hook = {due_hook!r}

async def stop_after_write(self, receipt, result, **kwargs):
    native_edit = receipt["tool"] == tool and result["success"]
    if native_edit and not settled:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(40)
    await settle(self, receipt, result, **kwargs)
    if native_edit and settled and (not post_hook or due_hook):
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(40)

async def stop_after_post_hook(self, *, extra, **kwargs):
    hook = self.extra.get("pending_tool_hook") or {{}}
    settling_edit = (post_hook and hook == {{"phase": "post_tool", "tool": "patch_file"}}
                     and "pending_tool_hook" in extra and extra["pending_tool_hook"] is None)
    if settling_edit and skip_hook:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(40)
    await checkpoint(self, extra=extra, **kwargs)
    if settling_edit and not skip_hook:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(40)

DarwinEffectCheckpoint.settle = stop_after_write
DarwinRecording.checkpoint = stop_after_post_hook
main()
"""]
    provider = Script()
    proposals = []
    reflections = []
    arguments = {"path": ("checkout/" if corrected else "") + file.name}
    if native_tool == "write_file":
        arguments["content"] = "AFTER\n"
    elif partial_edit:
        arguments["edits"] = [{"old": "BEFORE", "new": "AFTER"}, {"old": "MISSING", "new": "UNUSED"}]
    else:
        arguments.update(old_string="BEFORE", new_string="AFTER")

    def answer(body):
        messages = json.dumps(body["messages"])
        assert "NEW_SCOPE_AFTER_RESTART" not in messages
        if "You are a reflective AI agent" in messages:
            if partial_edit and proposals == ["read", "edit"]:
                reflections.append("\n".join(row["content"] for row in body["messages"] if isinstance(row["content"], str)))
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        assert "LITERAL_ORIGINAL_SCOPE" in messages
        if "strategic planning agent" in messages:
            return "1. Inspect the candidate.\n2. Repair it.\n3. Report."
        if not proposals:
            proposals.append("read")
            return "before-read", "read_file_lines", {"path": file.name, "offset": 1, "limit": 1}
        if len(proposals) == 1:
            proposals.append("edit")
            return "approved-edit", native_tool, arguments
        if observe_edit:
            assert "saved_file_edit" in messages and "candidate.txt" in messages
            if skip_hook:
                assert "skipped an interrupted local post-tool hook" in messages
            if corrected:
                assert "edit_path_resolution" in messages and "checkout/candidate.txt" in messages
            proposals.append("answer")
            return "Final Answer: The earlier edit has been recovered."
        assert "approved post-image observed" in messages
        if len(proposals) == 2:
            assert "before-read" in messages or "BEFORE" in messages
            proposals.append("duplicate")
            return "repeated-patch", native_tool, arguments
        proposals.append("answer")
        assert "covered by Darwin recovery" in messages
        return "Final Answer: The earlier edit has been recovered."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        observation = "false" if boundary == "post-image" else "true"
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_max_iterations = 6\n"
                           + f"repl_observe_file_edits = {observation}\n"
                           + ("reflect_initial_context = true\n" if partial_edit else "")
                           + "\n[wairu.hooks]\nrequire_pre_tool = true\n"
                           + "pre_tool = " + json.dumps([sys.executable, "-B", str(guard)]) + "\n"
                           + (f"post_tool = {json.dumps([sys.executable, '-B', str(post)])}\n"
                              if post_hook else "")
                           + "\n[wairu.project]\nscoped_instructions = true\n")
        traces = tmp_path / "traces"
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "edit-recovery",
                   "--tui-backend", "avui", "--trace-dir", str(traces)]
        with Peer([*launcher, *options, "--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py"],
                  env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Repair and verify the candidate.\r")
            if boundary != "pre-tool-hook":
                peer.terminal(b"/allow 1")
                assert file.read_text() == "BEFORE\n" and not ledger.exists()
                peer.send(b"/allow 1\r")
            while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                if select.select([peer.output], [], [], 0.025)[0] and peer.process.poll() is None:
                    peer.read("Darwin native edit crash barrier")
            assert barrier.is_file() and not ledger.exists()
            assert file.read_text() == ("BEFORE\n" if boundary == "pre-tool-hook" else "AFTER\n")
            peer.kill()
        before = len(provider.requests)
        turns = invoke(workspace, env, profile, "turn", "list")
        assert turns.returncode == 0, turns.stderr
        [turn] = [row["id"] for row in json.loads(turns.stdout) if row.get("engine") == "darwin"]
        shown = invoke(workspace, env, profile, "turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        status = json.loads(shown.stdout)
        assert status["state"] == "open" and status["iterations"] == 1
        if boundary == "pre-tool-hook":
            assert status["pending_tool_hook"] == {"phase": "pre_tool", "tool": "patch_file"}
            assert status["effect"] is None and "skippable_post_tool_hook" not in status
        else:
            assert status["effect"]["tool"] == native_tool
            expected_state = ("failed" if partial_edit else "succeeded") if native_settled else "started"
            assert status["effect"]["state"] == expected_state
            effect_id = status["effect"]["id"]
            if due_hook:
                assert status["due_local_post_tool_hook"] == {
                    "effect": effect_id, "tool": native_tool, "has_saved_input": True,
                }
                assert not hook_input.exists() and "pending_tool_hook" not in status
            elif skip_hook:
                assert status["skippable_post_tool_hook"] == {
                    "effect": effect_id, "tool": native_tool, "phase": "post_tool",
                }
            elif observe_edit or boundary == "changed-after-write":
                assert status["pending_file_observation"] == {"effect": effect_id, "tool": native_tool, "iteration": 2}

        instructions.write_text("NEW_SCOPE_AFTER_RESTART\n")
        if partial_edit:
            text = profile.read_text()
            assert text.count("reflect_initial_context = true") == 1
            profile.write_text(text.replace("reflect_initial_context = true", "reflect_initial_context = false"))
        if boundary == "changed-after-write":
            file.write_text("ANOTHER EDIT\n")
        with Peer([str(entry), *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            if boundary == "pre-tool-hook":
                peer.terminal(b"The pre_tool hook for patch_file")
            else:
                peer.terminal(f"Last native effect {native_tool}".encode())
                if skip_hook:
                    peer.terminal(b"/recovery skip-hook")
                else:
                    peer.terminal(b"/resume-turn")
            peer.send(b"/resume-turn\r")
            if boundary in {"changed-after-write", "pre-tool-hook"}:
                peer.terminal(b"Darwin's pre_tool hook for patch_file" if boundary == "pre-tool-hook"
                              else b"has an unknown outcome")
                assert len(provider.requests) == before and not ledger.exists()
            else:
                if skip_hook:
                    peer.terminal(b"Darwin's post_tool hook for patch_file has an unknown outcome")
                    assert len(provider.requests) == before and not ledger.exists()
                    cursor = f"{turn[:8]}/{status['through_seq']}"
                    peer.send(f"/recovery skip-hook {cursor} --resume\r".encode())
                # The only approval after recovery is the saved terminal verifier.
                peer.terminal(b"/allow 1")
                assert file.read_text() == "AFTER\n" and not ledger.exists()
                peer.send(b"/allow 1\r")
                peer.terminal(b"Required shell check passed")
                peer.terminal(b"The earlier edit has been recovered")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        shown = invoke(workspace, env, profile, "turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        status = json.loads(shown.stdout)
        if boundary in {"changed-after-write", "pre-tool-hook"}:
            assert status["state"] == "open"
            assert file.read_text() == ("BEFORE\n" if boundary == "pre-tool-hook" else "ANOTHER EDIT\n")
            assert not ledger.exists()
            assert guard_ledger.read_text().splitlines() == ["read_file_lines", "patch_file"]
            return
        assert status["state"] == "completed" and status["required_check"]["status"] == "passed"
        if due_hook:
            assert "due_local_post_tool_hook" not in status
            summary = json.loads(hook_input.read_text())
            assert summary["tool"] == native_tool and summary["success"] and summary["error"] is None
            payload = json.loads(summary["result"])
            assert payload["revision"] == "sha256:" + hashlib.sha256(b"AFTER\n").hexdigest()
            assert payload["replaced"] == 1
        if skip_hook:
            assert status["last_skipped_post_tool_hook"]["effect"] == effect_id
            assert status["last_skipped_post_tool_hook"]["outcome"] == "unknown"
        assert status["usage"]["model_attempts"] == len(provider.requests)
        assert not provider.failures
        assert proposals == (["read", "edit", "answer"] if observe_edit else ["read", "edit", "duplicate", "answer"])
        if partial_edit:
            [reflection] = reflections
            assert reflection.count("LITERAL_ORIGINAL_SCOPE") == 1
            assert "NEW_SCOPE_AFTER_RESTART" not in reflection
            start = reflection.find('{"source": "saved_file_edit"')
            assert start >= 0, reflection
            feedback, _ = json.JSONDecoder().raw_decode(reflection[start:])
            assert feedback["applied"] == feedback["failed"] == 1
            assert "Only part of the approved edit applied" in feedback["error"]
        trace = invoke(workspace, env, profile, "trace", "timeline", "--turn", turn)
        assert trace.returncode == 0, trace.stderr
        timeline = json.loads(trace.stdout)
        assert len(timeline["captures"]) == 2 and all(segment["registered"] for segment in timeline["captures"])
        attempts = [row for row in timeline["events"] if row["kind"] == "attempt.started"]
        assert len(attempts) == len(provider.requests)
        assert all(row["outcome"] == "completed" for row in attempts)
        assert [row for row in timeline["darwin"]["native_effects"] if row["tool"] == native_tool] == [
            {"id": effect_id, "tool": native_tool, "state": "failed" if partial_edit else "succeeded", "recovered": True},
        ]
        if observe_edit:
            watch = invoke(workspace, env, profile, "turn", "watch", turn, "--json", "--once")
            assert watch.returncode == 0, watch.stderr
            frames = [json.loads(line) for line in watch.stdout.splitlines()]
            [recorded] = [event for row in frames for event in row.get("events", ())
                          if event["type"] == "darwin.observation_committed"]
            assert recorded["effect"] == effect_id and recorded["iteration"] == 2 and recorded["tool"] == native_tool
    assert ledger.read_text().splitlines() == ["verified"]
    assert guard_ledger.read_text().splitlines() == ["read_file_lines", native_tool, "run_command"]
    if post_hook:
        assert post_ledger.read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    captures = [inspect_trace(path) for path in traces.glob("*.jsonl")]
    assert len(captures) == 2 and all(report["turn_id"] == turn for report in captures)
    [finished] = [report for report in captures if report["closed"]]
    resumed_patches = [call for call in finished["tool_calls"] if call["tool"] == native_tool]
    if observe_edit:
        assert resumed_patches == []
    else:
        [duplicate] = resumed_patches
        assert duplicate["last_observation"] == "call.blocked" and duplicate["approval_wait_ns"] is None


@pytest.mark.parametrize("streamed,change_source", [(False, False), (False, True), (True, True)],
                         ids=["buffered-exact", "buffered-changed", "streamed-changed"])
def test_classic_darwin_reopens_an_exact_decision_after_a_saved_read(tmp_path, monkeypatch, streamed, change_source):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("ORIGINAL_CANDIDATE_VALUE\n")
    provider = Script()
    before_retry = None
    planning_calls = 0

    def answer(body):
        nonlocal before_retry, planning_calls
        wire = json.dumps(body["messages"])
        if "strategic planning agent" in wire:
            planning_calls += 1
            if planning_calls == 1:
                return "PLAN:\n1. Read the candidate.\n2. Report its value.\nREASONING:\nUse the verified file."
            return "PLAN:\n1. Change the plan.\n2. Report later."
        if "ORIGINAL_CANDIDATE_VALUE" in wire:
            if before_retry is None:
                before_retry = body
                return None
            return "Final Answer: The original candidate value is verified."
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: no\nPROGRESS: 0.5"
        return "saved-source", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text() + "repl_record_turns = true\nrepl_read_observation_bytes = 4096\n"
        if streamed:
            config += "repl_stream_native_decisions = true\n"
        profile.write_text(config)
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "run", "--engine", "darwin",
                   "--no-tui", "--session", "classic-saved-source"]
        with Peer(command, env, workspace, 65, tmp_path / "original.log") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"Read the candidate and report its value.\r")
            peer.terminal(b"Use /recovery to inspect the recorded turn.")
            stopped = _recorded_darwin_status(workspace, env, profile)
            assert stopped["pending_provider_at"] == 3 and len(provider.requests) == 3
            assert before_retry is not None and bool(before_retry.get("stream")) == streamed
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        if change_source:
            target.write_text("New operator value\n")
        with Peer(command, env, workspace, 60, tmp_path / "resumed.log") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Darwin model attempt 3 is unconfirmed")
            assert len(provider.requests) == 3
            peer.send(b"/resume-turn --retry-provider-at 3\r")
            expected = b"was changed during the resend check" if change_source else b"The original candidate value is verified."
            alternate = b"The original candidate value is verified." if change_source else b"Use /recovery to inspect the recorded turn."
            assert peer.terminal(expected, alternate) == expected
            if change_source:
                assert len(provider.requests) == 3 and target.read_text() == "New operator value\n"
                shown = _recorded_darwin_status(workspace, env, profile)
                assert shown["terminal_source_block"] == {"attempt": 3, "path": target.name, "state": "changed"}
            else:
                assert [request["body"] for request in provider.requests[3:]] == [before_retry]
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert planning_calls == 1 and not provider.failures


@pytest.mark.parametrize("method", ["command", "picker", "shared-picker", "classic-picker"])
def test_avui_resumes_an_unconfirmed_darwin_attempt_only_after_explicit_retry(tmp_path, monkeypatch, method):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    started, release = Event(), Event()
    provider = Script()

    def hold_response():
        started.set()
        release.wait(35)
        return None

    def answer(body):
        if len(provider.requests) == 1:
            return hold_response
        assert "strategic planning agent" in json.dumps(body["messages"])
        return "1. Read the fixture.\n2. Answer."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_max_model_attempts = 2\n"
                           + ("repl_shared_provider_retry = true\n" if method == "shared-picker" else ""))
        command = [str(entry), "--config", str(profile), "run", "--engine", "darwin",
                   "--session", "retry-fixture", "--tui-backend", "avui"]
        try:
            with Peer(command, env, workspace, 45, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Read the fixture and report.\r")
                assert started.wait(20)
                peer.kill()
        finally:
            release.set()

        turns = invoke(workspace, env, profile, "turn", "list")
        [turn] = [row["id"] for row in json.loads(turns.stdout) if row.get("engine") == "darwin"]
        usage = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--json")
        assert usage.returncode == 0, usage.stderr
        report = json.loads(usage.stdout)
        assert (report["scope"], report["state"], report["unconfirmed_attempt"]) == ("interactive", "open", 1)
        [request] = report["requests"]
        assert (request["number"], request["outcome"]) == (1, "started")
        assert "prompt_tokens" not in request and "completion_tokens" not in request
        assert "Read the fixture and report" not in usage.stdout
        assert len(provider.requests) == 1
        classic = method == "classic-picker"
        reopen = [*command[:-2], "--no-tui"] if classic else command
        with Peer(reopen, env, workspace, 65, tmp_path / "resumed.log") as peer:
            peer.terminal(b"wairu [retry-fixture]" if classic else b"Enter sends")
            if classic:
                peer.send(f"/usage turn {turn} --attempts\r".encode())
            else:
                peer.send(f"/usage turn {turn[:12]}".encode())
                peer.terminal(f"{turn} · Recorded Darwin conversation turn".encode())
                peer.send(b"\t --attempts\r")
            peer.terminal(b"usage unavailable")
            assert len(provider.requests) == 1
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Darwin model attempt 1 is unconfirmed")
            assert len(provider.requests) == 1
            if method == "command":
                peer.send(b"/resume-turn --retry-provider-at 1\r")
            elif classic:
                peer.send(b"/recovery pick\r")
                peer.terminal(b"Choose an action, blank cancels")
                peer.send(b"1\r")
                peer.terminal(b"Type confirm to proceed")
                assert len(provider.requests) == 1
                peer.send(b"confirm\r")
            else:
                def preview():
                    peer.send(b"/recovery pick\r")
                    peer.terminal(b"Darwin turn recovery")
                    peer.terminal(b"Review provider resend")
                    peer.send(b"\r")
                    peer.terminal(b"Authorize resend and resume")

                preview()
                assert len(provider.requests) == 1
                if method == "shared-picker":
                    from wairu.sessions.darwin_recording import find_darwin_recording
                    from wairu.sessions.journal import SessionJournal

                    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                    recording = find_darwin_recording(turn, include_interactive=True,
                                                      journal=journal, workspace=str(workspace))
                    recording.load()
                    asyncio.run(recording.record_operator_interrupt())
                    peer.send(b"\x1b[B\r")
                    peer.terminal(b"The Darwin turn changed")
                    assert len(provider.requests) == 1
                    recording.load()
                    assert not recording.provider_retry_authorizations
                    preview()
                peer.send(b"\x1b[B\r")
            peer.terminal(b"Darwin reached its model attempt limit")
            assert len(provider.requests) == 2
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        if method == "shared-picker":
            recording.load()
            [consent] = list(recording.provider_retry_authorizations.values())
            assert consent["attempt"] == 1 and consent["attempt_at"] == recording.attempt_sequences[1]
            assert provider.requests[0]["body"] == provider.requests[1]["body"]
        shown = invoke(workspace, env, profile, "turn", "show", turn)
        assert shown.returncode == 0, shown.stderr
        saved = json.loads(shown.stdout)
        assert saved["state"] == "open" and saved["pending_provider_at"] is None
        assert saved["usage"]["model_attempts"] == 2 and not provider.failures


@pytest.mark.parametrize("boundary", [
    "waiting", "changed", "denied", "provider-response", "stream-response", "guard-allowed", "guard-denied",
    "corrected-before-guard", "corrected-waiting", "corrected-competing-path", "corrected-denied",
])
def test_avui_restores_exact_native_edit_before_dispatch(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    file = workspace / "candidate.txt"
    file.write_text("BEFORE\n")
    barrier, guard_log = tmp_path / "denial", tmp_path / "guards"
    guard = tmp_path / "guard.py"
    corrected = boundary.startswith("corrected-")
    proposed_path = f"{workspace.name}/{file.name}" if corrected else file.name
    denied_by_guard = boundary == "guard-denied"
    denied_at_review = boundary in {"denied", "corrected-denied"}
    before_guard = boundary in {"provider-response", "stream-response", "corrected-before-guard"}
    before_review = before_guard or boundary in {"guard-allowed", "guard-denied"}
    guard.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        f"with Path({str(guard_log)!r}).open('a') as out: print(os.environ['WAIRU_TOOL_NAME'], file=out)\n"
        + (f"assert json.load(sys.stdin)['path'] == {file.name!r}\n" if corrected else "")
        + f"raise SystemExit({int(denied_by_guard)})\n"
    )
    first = [str(entry)]
    if denied_at_review:
        first = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_approval import DarwinApprovalRecorder
deny = DarwinApprovalRecorder.deny
async def pause(self, *args):
    await deny(self, *args)
    Path({str(barrier)!r}).touch()
    await asyncio.sleep(35)
DarwinApprovalRecorder.deny = pause
main()
"""]
    elif before_review:
        condition = "'pre_tool' not in decision" if before_guard else "'pre_tool' in decision"
        if corrected:
            condition += " and 'path_correction' in decision"
        first = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
checkpoint = DarwinRecording.checkpoint
async def pause(self, *, extra, **kwargs):
    await checkpoint(self, extra=extra, **kwargs)
    if (decision := extra.get("pending_native_decision")) and {condition}:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(35)
DarwinRecording.checkpoint = pause
main()
"""]
    provider = Script()
    decisions = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            decisions.append("plan")
            return "1. Apply the proposed correction.\n2. Report the outcome."
        if len(decisions) == 1:
            decisions.append("patch")
            return "original-native-proposal", "patch_file", {
                "path": proposed_path, "old_string": "BEFORE", "new_string": "AFTER-EXACT",
            }
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        decisions.append("answer")
        if denied_at_review:
            assert "denied" in messages and file.read_text() == "BEFORE\n"
        elif denied_by_guard:
            assert "blocked by pre_tool hook" in messages and file.read_text() == "BEFORE\n"
        elif boundary in {"changed", "corrected-competing-path"}:
            assert "stale_target" in messages
        else:
            assert "AFTER-EXACT" in messages and file.read_text() == "AFTER-EXACT\n"
        return "Final Answer: The resumed proposal was settled."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        streams = boundary in {"stream-response", "corrected-before-guard"}
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_max_iterations = 6\n"
                           + f"repl_stream_native_decisions = {str(streams).lower()}\n"
                           + "repl_correct_edit_prefixes = true\n"
                           + ("tool_argument_feedback = false\n" if boundary == "corrected-before-guard" else "")
                           + "\n[wairu.hooks]\npre_tool = "
                           + json.dumps([sys.executable, "-B", str(guard)]) + "\n")
        options = ["--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "approval-recovery"]
        if corrected:
            captures = tmp_path / "captures"
            captures.mkdir()
            options += ["--trace-dir", str(captures)]
        with Peer([*first, *options], env, workspace, 45, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Make the exact candidate edit and report it.\r")
            if not before_review:
                peer.terminal(b"/allow 1")
                peer.terminal(b"+AFTER-EXACT")
                if boundary == "corrected-waiting":
                    peer.send(b"\x1br")
                    peer.terminal(b"Review approval 1")
                    peer.terminal(proposed_path.encode())
                if denied_at_review:
                    peer.send(b"/deny 1\r")
            if denied_at_review or before_review:
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert barrier.is_file()
            assert file.read_text() == "BEFORE\n"
            assert guard_log.exists() == (not before_guard)
            peer.kill()
        before = len(provider.requests)
        assert decisions == ["plan", "patch"]
        assert [request["body"].get("stream", False) for request in provider.requests] == [False, streams]
        if streams:
            [row] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            saved = json.loads(invoke(workspace, env, profile, "turn", "show", row["id"]).stdout)
            assert saved["usage"]["total_tokens"] == 50
            attempt_page = json.loads(invoke(workspace, env, profile, "turn", "usage", row["id"], "--attempts", "--json").stdout)
            [streamed] = [attempt for attempt in attempt_page["requests"] if "native_stream_timing" in attempt]
            original_timing = streamed["native_stream_timing"]
            assert original_timing["attempt"] == 2 and original_timing["confirmed"] is True
            assert 0 <= original_timing["first_tool_fragment_ns"] <= streamed["elapsed_ns"]
            assert "first_text_ns" not in original_timing
            # A saved turn keeps its transport setting across profile edits.
            profile.write_text(profile.read_text().replace("repl_stream_native_decisions = true",
                                                            "repl_stream_native_decisions = false"))
        if corrected:
            profile.write_text(profile.read_text().replace("repl_correct_edit_prefixes = true",
                                                            "repl_correct_edit_prefixes = false"))
        if boundary == "changed":
            file.write_text("BEFORE\nUNRELATED CHANGE\n")
        if boundary == "corrected-competing-path":
            competing = workspace / proposed_path
            competing.parent.mkdir()
            competing.write_text("BEFORE\n")
        with Peer([str(entry), *options], env, workspace, 45, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"Saved decision patch_file from model attempt 2" if before_review else b"Saved proposal patch_file")
            peer.send(b"/resume-turn\r")
            if boundary in {"waiting", "provider-response", "stream-response", "guard-allowed",
                            "corrected-before-guard", "corrected-waiting"}:
                peer.terminal(b"/allow 1")
                peer.terminal(b"+AFTER-EXACT")
                assert len(provider.requests) == before
                assert file.read_text() == "BEFORE\n"
                peer.send(b"/allow 1\r")
                peer.terminal(b"The resumed proposal was settled.")
            elif boundary == "changed":
                assert peer.terminal(b"The resumed proposal was settled.", b"/allow 1") == b"The resumed proposal was settled."
                assert len(provider.requests) > before
                assert file.read_text() == "BEFORE\nUNRELATED CHANGE\n"
            elif boundary == "corrected-competing-path":
                assert peer.terminal(b"The resumed proposal was settled.", b"/allow 1") == b"The resumed proposal was settled."
                assert len(provider.requests) > before
                assert file.read_text() == competing.read_text() == "BEFORE\n"
            else:
                marker = peer.terminal(b"The resumed proposal was settled.", b"/allow 1")
                assert marker == b"The resumed proposal was settled."
                assert file.read_text() == "BEFORE\n"
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        if streams:
            assert provider.requests[-1]["body"]["stream"] is True
            attempt_page = json.loads(invoke(workspace, env, profile, "turn", "usage", row["id"], "--attempts", "--json").stdout)
            by_number = {attempt["number"]: attempt for attempt in attempt_page["requests"]}
            assert by_number[2]["native_stream_timing"] == original_timing
            assert any("first_text_ns" in attempt.get("native_stream_timing", {}) for attempt in by_number.values())
        if corrected:
            [row] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            result = json.loads(invoke(workspace, env, profile, "turn", "show", row["id"]).stdout)
            if boundary == "corrected-competing-path" or denied_at_review:
                assert result["native_effects_count"] == 0
            else:
                assert result["native_effects_count"] == 1 and result["state"] == "completed"
                timeline = invoke(workspace, env, profile, "trace", "timeline", "--turn", row["id"])
                assert timeline.returncode == 0, timeline.stderr
                report = json.loads(timeline.stdout)
                [effect] = [call["journal"] for capture in report["captures"] for call in capture["tool_calls"]
                            if call["tool"] == "patch_file" and "effect_at" in call.get("journal", {})]
                assert effect["model_call"] == 2 and effect["effect_at"] > effect["review_at"]
        assert not provider.failures
    assert guard_log.read_text().splitlines() == ["patch_file"]


@pytest.mark.parametrize("failure", ["truncated", "byte-limit"])
def test_avui_fences_unconfirmed_darwin_native_stream(tmp_path, monkeypatch, failure):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    file = workspace / "candidate.txt"
    file.write_text("BEFORE\n")
    provider = Script()
    completion = replacement.completion
    truncated_once = False

    def break_stream(body, answer):
        nonlocal truncated_once
        content_type, payload = completion(body, answer)
        if failure == "truncated" and body.get("stream") and not truncated_once:
            truncated_once = True
            first = json.loads(payload.split("\n\n", 1)[0].removeprefix("data: "))
            call = first["choices"][0]["delta"]["tool_calls"][0]
            call["function"]["arguments"] = '{"path":'
            return content_type, "data: " + json.dumps(first) + "\n\n"
        return content_type, payload

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Correct the candidate.\n2. Report the result."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if file.read_text() == "AFTER\n":
            return "Final Answer: The recovered stream was applied."
        return "incomplete-edit", "patch_file", {"path": file.name, "old_string": "BEFORE", "new_string": "AFTER"}

    monkeypatch.setattr(replacement, "completion", break_stream)
    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_stream_native_decisions = true\n"
                           + ("repl_stream_decision_bytes = 8\n" if failure == "byte-limit" else ""))
        command = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "unconfirmed-stream"]
        with Peer(command, env, workspace, 45, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Edit the candidate and report it.\r")
            assert peer.terminal(b"verified decision", b"/allow 1") == b"verified decision"
            peer.kill()
        with Peer(command, env, workspace, 45, tmp_path / "restored.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Darwin model attempt 2 is unconfirmed")
            assert [request["body"].get("stream", False) for request in provider.requests] == [False, True]
            [row] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            saved = json.loads(invoke(workspace, env, profile, "turn", "show", row["id"]).stdout)
            assert saved["pending_provider_at"] == 2 and saved["native_effects_count"] == 0
            assert "pending_native_decision" not in saved and "pending_approval" not in saved
            usage = json.loads(invoke(workspace, env, profile, "turn", "usage", row["id"], "--json").stdout)
            timing = usage["native_stream_timing"]
            assert timing["streams"] == 1 and timing["confirmed"] == 0
            assert timing["first_content"] == {"measured": 0, "p50_ns": None, "p95_ns": None}
            assert file.read_text() == "BEFORE\n"
            if failure == "truncated":
                peer.send(b"/resume-turn --retry-provider-at 2\r")
                peer.terminal(b"/allow 1")
                assert any(request["body"].get("stream") for request in provider.requests[2:])
                assert file.read_text() == "BEFORE\n"
                peer.send(b"/allow 1\r")
                peer.terminal(b"The recovered stream was applied.")
                assert file.read_text() == "AFTER\n"
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not provider.failures


@pytest.mark.parametrize("finish", ["settle", "kill"])
def test_mixed_avui_tracks_darwin_stream_activity_without_sharing_content(tmp_path, monkeypatch, finish):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from tests.integration.test_guarded_coding_recovery import guarded_coding
    from tests.unit.test_session_history import add_turn
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.live_response import live_response_supported

    if not live_response_supported():
        pytest.skip("requires Linux peer credentials")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    accepted, release = Event(), Event()
    private = "Private model draft that must never reach the companion."
    final = "The saved Darwin answer."

    def respond(request, wire):
        if not wire.get("stream"):
            assert "strategic planning agent" in json.dumps(wire["messages"])
            mime, payload = replacement.completion(wire, "1. Inspect the task.\n2. Return the answer.")
            encoded = payload.encode()
            request.send_response(200)
            request.send_header("Content-Type", mime)
            request.send_header("Content-Length", str(len(encoded)))
            request.end_headers()
            request.wfile.write(encoded)
            return

        mime, payload = replacement.completion(wire, f"Thought: {private}\nFinal Answer: {final}")
        first, end = payload.split("\n\n", 1)
        frame = json.loads(first.removeprefix("data: "))
        frame["choices"][0]["delta"]["content"] = f"Thought: {private}\n"
        prefix = f"data: {json.dumps(frame)}\n\n".encode()
        frame["choices"][0]["delta"] = {"content": f"Final Answer: {final}"}
        remainder = f"data: {json.dumps(frame)}\n\n{end}".encode()
        request.send_response(200)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(prefix) + len(remainder)))
        request.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            request.wfile.write(prefix)
            request.wfile.flush()
            accepted.set()
            assert release.wait(90)
            request.wfile.write(remainder)

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as fixture, ExitStack() as stack:
        with fixture.config.open("a") as profile:
            profile.write(
                '\n[agents.reflection]\nmode="on_failure"\n'
                '[wairu.darwin]\nrepl_record_turns=true\nrepl_stream_native_decisions=true\n'
            )
        env = fixture.env
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        anchor = add_turn(journal, "mixed-live", "Earlier Lite task.", "Earlier Lite answer.", workspace=str(tmp_path))
        command = [*fixture.exe, "run", "--engine", "darwin", "--session", "mixed-live", "--tui-backend", "avui"]
        if finish == "settle":
            budget = fixture.cli("budget", "create", "--usd", "1", "--max-output-tokens", "1024")["budget_id"]
            command += ["--budget", budget]
        entry = str(Path(sys.executable).with_name("wairu"))
        endpoint = tmp_path / "host.sock"
        viewer_log = tmp_path / "observer.log"
        viewer_home = tmp_path / "observer"
        attach = [entry, "turn", "attach", anchor, "--conversation", "--include-darwin", "--socket", str(endpoint)]

        async def read(host, *, turn=None):
            async with ready_socket(host, endpoint, tmp_path, request_timeout=5) as client:
                return await client.read_live_response(turn or anchor, conversation=turn is None, include_darwin=True)

        try:
            host = stack.enter_context(local_host(tmp_path, tmp_path, endpoint, "--read-only", env=env))
            owner = stack.enter_context(Peer(command, env, tmp_path, 95, tmp_path / "owner.log", screen=True))
            owner.visible("Enter sends")
            owner.send(b"Report the result of the fixture task.\r")
            assert accepted.wait(25)
            follower = stack.enter_context(Peer(attach, {**env, "HOME": str(viewer_home)}, tmp_path, 95, viewer_log, screen=True))
            follower.visible("Choosing the next action", "1 stream frame")
            first = asyncio.run(read(host))
            assert first["state"] == "running" and first["engine"] == "darwin" and first["phase"] == "think"
            assert first["position"] > first["attempt_seq"] and first["turn_id"] != anchor
            direct = asyncio.run(read(host, turn=first["turn_id"]))
            assert direct == {key: value for key, value in first.items() if key not in ("anchor_turn_id", "position")}
            assert private not in json.dumps(first) and "text" not in first
            host.kill()
            assert host.wait(timeout=5) < 0
            follower.visible("progress unavailable")
            host = stack.enter_context(local_host(tmp_path, tmp_path, endpoint, "--read-only", env=env))
            follower.visible("Choosing the next action", "1 stream frame")
            assert asyncio.run(read(host)) == first
            if finish == "kill":
                owner.kill()
                follower.visible("progress unavailable")
                cut = asyncio.run(read(host))
                assert cut == {key: ("unavailable" if key == "state" else value)
                               for key, value in first.items() if key != "frames"}
            else:
                release.set()
                follower.visible(final)
                owner.visible(final)
                assert asyncio.run(read(host))["state"] == "idle"
                owner.send(b"/quit\r")
                assert owner.process.wait(timeout=10) == 0
            follower.send(b"\x11")
            assert follower.process.wait(timeout=10) == 0
        finally:
            release.set()
        assert len(fixture.calls) == 2
        assert private.encode() not in viewer_log.read_bytes()
        assert not (viewer_home / ".local/share/wairu/journal").exists()


@pytest.mark.parametrize("boundary", ["live-file", "cold-file", "cold-shell", "cold-denial", "stale-file", "stale-cut"])
def test_darwin_shared_review_is_exact_after_owner_cut(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("BEFORE\n")
    shell_script = workspace / "fixture.py"
    shell_script.write_text("from pathlib import Path\nwith Path('invocations').open('a') as out: print('run', file=out)\n")
    ledger = workspace / "invocations"
    socket_path = tmp_path / "host.sock"
    provider = Script()
    shell = boundary == "cold-shell"
    approved = boundary != "cold-denial"
    stale = boundary in {"stale-file", "stale-cut"}
    stale_observed = False
    refreshed = False
    proposed_again = False
    issued = False

    def answer(body):
        nonlocal issued, stale_observed, refreshed, proposed_again
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Apply the requested fixture action.\n2. Report the verified outcome."
        if not issued:
            issued = True
            if shell:
                return "single-action", "run_command", {"command": f"{sys.executable} -B {shell_script.name}"}
            return "single-action", "patch_file", {"path": source.name, "old_string": "BEFORE", "new_string": "AFTER"}
        if stale and "stale_target" in messages:
            stale_observed = True
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        if stale and not refreshed:
            assert stale_observed
            refreshed = True
            return "refresh-source", "read_file_lines", {"path": source.name, "offset": 1, "limit": 2}
        if boundary == "stale-file" and not proposed_again:
            assert "EXTERNAL CHANGE" in messages and source.read_text() == "BEFORE\nEXTERNAL CHANGE\n"
            proposed_again = True
            return "fresh-edit", "patch_file", {"path": source.name, "old_string": "BEFORE", "new_string": "REFRESHED",
                                               "expected_revision": "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()}
        if stale:
            assert source.read_text() == ("BEFORE\n" if boundary == "stale-cut" else "REFRESHED\nEXTERNAL CHANGE\n")
        return "Final Answer: The fixture review settled."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "TMPDIR"):
            monkeypatch.setenv(key, env[key])
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_share_approvals = true\n")
        command = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "shared-review"]

        async def socket_ready(host, path):
            async with ready_socket(host, path, workspace):
                pass

        def request(path, *options):
            return invoke(workspace, env, profile, "turn", "review", turn_id, "--socket", str(path), *options)

        with local_host(workspace, env["HOME"], socket_path, command=(str(entry), "host")) as host:
            asyncio.run(socket_ready(host, socket_path))
            with Peer(command, env, workspace, 55, tmp_path / "owner.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Apply the exact fixture action and report the result.\r")
                peer.terminal(b"/allow 1")
                [row] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                turn_id = row["id"]
                reply = request(socket_path)
                assert reply.returncode == 0, reply.stderr
                view = json.loads(reply.stdout)["review"]
                assert view["decision"] == "waiting"
                assert len(provider.requests) == 2 and source.read_text() == "BEFORE\n" and not ledger.exists()
                if shell:
                    assert view["shell"]["working_directory"] == str(workspace)
                    assert view["shell"]["command"].endswith(" -B fixture.py")
                else:
                    assert view["file"]["path"] == source.name and "+AFTER" in view["file"]["diff"]
                review_id = view["review_id"]
                if boundary == "live-file":
                    readonly = tmp_path / "observer.sock"
                    with local_host(workspace, env["HOME"], readonly, "--read-only",
                                    command=(str(entry), "host")) as observer:
                        asyncio.run(socket_ready(observer, readonly))
                        assert json.loads(request(readonly).stdout)["review"] == view
                        assert request(readonly, "--approve", review_id).returncode != 0
                    assert request(socket_path, "--approve", "0" * 64).returncode != 0
                    decided = request(socket_path, "--approve", review_id)
                    assert decided.returncode == 0, decided.stderr
                    receipt = json.loads(decided.stdout)
                    peer.terminal(b"The fixture review settled.")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
                else:
                    peer.kill()
            if boundary != "live-file":
                decided = request(socket_path, "--approve" if approved else "--deny", review_id)
                assert decided.returncode == 0, decided.stderr
                receipt = json.loads(decided.stdout)
                assert source.read_text() == "BEFORE\n" and not ledger.exists() and len(provider.requests) == 2

        if boundary != "live-file":
            if stale:
                source.write_text("BEFORE\nEXTERNAL CHANGE\n")
            if boundary == "stale-cut":
                cut_stale_receipt = """\
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
checkpoint = DarwinRecording.checkpoint
async def interrupt(self, **kwargs):
    await checkpoint(self, **kwargs)
    if kwargs['extra'].get('last_stale_file_review'):
        os._exit(85)
DarwinRecording.checkpoint = interrupt
main()
"""
                with Peer([sys.executable, "-B", "-c", cut_stale_receipt, *command[1:]], env, workspace, 45,
                          tmp_path / "stale-cut.log") as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(b"/resume-turn\r")
                    assert peer.process.wait(timeout=30) == 85
                assert len(provider.requests) == 2 and source.read_text() == "BEFORE\nEXTERNAL CHANGE\n"
                source.write_text("BEFORE\n")
            with Peer(command, env, workspace, 45, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                marker = b"The fixture review settled."
                if boundary == "stale-file":
                    assert peer.terminal(marker, b"/allow 1") == b"/allow 1"
                    assert proposed_again and source.read_text() == "BEFORE\nEXTERNAL CHANGE\n"
                    peer.send(b"/allow 1\r")
                    peer.terminal(marker)
                else:
                    assert peer.terminal(marker, b"/allow 1") == marker
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        with local_host(workspace, env["HOME"], socket_path, command=(str(entry), "host")) as replacement_host:
            asyncio.run(socket_ready(replacement_host, socket_path))
            replay = request(socket_path, "--approve" if approved else "--deny", review_id)
            assert replay.returncode == 0 and json.loads(replay.stdout) == receipt
            assert request(socket_path, "--deny" if approved else "--approve", review_id).returncode != 0
        assert receipt["approved"] is approved
        if shell:
            assert ledger.read_text().splitlines() == ["run"]
            reply = invoke(workspace, env, profile, "turn", "usage", turn_id, "--json")
            assert reply.returncode == 0, reply.stderr
            usage = json.loads(reply.stdout)
            windows = usage["wall_timing"]
            for category in ("approval_wait", "effect_to_result"):
                row = windows["categories"][category]
                assert row["measured"] == 1 and row["open"] == row["unmeasured"] == 0
                assert 0 <= row["wall_us"] <= windows["covered_us"] <= usage["journal_span_us"]
            assert "fixture.py" not in reply.stdout
        elif stale:
            assert stale_observed and refreshed
            assert source.read_text() == ("BEFORE\n" if boundary == "stale-cut" else "REFRESHED\nEXTERNAL CHANGE\n")
            status = json.loads(invoke(workspace, env, profile, "turn", "show", turn_id).stdout)
            assert status["state"] == "completed" and status["native_effects_count"] == int(boundary == "stale-file")
            rejection = status["last_stale_file_review"]
            assert rejection == {"sequence": rejection["sequence"], "tool": "patch_file", "iteration": 1,
                                 "previous_decision": "approved"}
            watched = invoke(workspace, env, profile, "turn", "watch", turn_id, "--once", "--json")
            frames = [event for line in watched.stdout.splitlines() for event in json.loads(line).get("events", ())]
            [invalidated] = [event for event in frames if event["type"] == "darwin.approval" and event["state"] == "stale"]
            assert invalidated["review_at"] == view["at"]
        else:
            assert source.read_text() == ("AFTER\n" if approved else "BEFORE\n")
        assert not provider.failures


@pytest.mark.parametrize("boundary", ["partial", "stale", "denied", "local", "post-hook"])
def test_avui_recorded_darwin_reviews_and_recovers_grouped_edits(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from wairu.plugins.text_edits import byte_revision

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    first, second = (workspace / name for name in ("first.txt", "second.txt"))
    for target in (first, second):
        target.write_text("BEFORE\n")
    note = "OWNER NOTE\n" if boundary == "stale" else ""
    ready = "READY\n"
    marker, verified, socket_path = (tmp_path / name for name in ("cut", "verified", "host.sock"))
    verifier = tmp_path / "verify.py"
    verifier.write_text("from pathlib import Path\nassert Path('first.txt').read_text() == 'READY\\n'\n"
                        f"assert Path('second.txt').read_text() == {ready + note!r}\n"
                        f"with Path({str(verified)!r}).open('a') as log: print('pass', file=log)\n")
    provider = Script()
    calls = []
    completed = b"Verified native edits to first.txt, second.txt."
    denied = b"The grouped review was denied."

    def edit(call, targets):
        calls.append(call)
        return call, "patch_files", {"files": [{
            "path": target.name, "expected_revision": byte_revision(target.read_bytes()),
            "edits": [{"old": "BEFORE", "new": "READY"}],
        } for target in targets]}

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert not calls
            assert "- patch_files:" in messages
            return "1. Update both reviewed files together.\n2. Deliver their verified revisions."
        if not calls:
            if "patch_files" not in {item["function"]["name"] for item in body.get("tools", ())}:
                return "Final Answer: The grouped writer is missing."
            return edit("original-group", (first, second))
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.4"
        if boundary == "denied":
            assert "denied" in messages.lower()
            return "Final Answer: The grouped review was denied."
        if calls == ["original-group"]:
            evidence = "stale_target" if boundary == "stale" else "saved_patch_files"
            assert evidence in messages
            calls.append("read-current")
            return "read-current", "read_file_lines", {"path": second.name, "offset": 1, "limit": 2}
        assert calls == ["original-group", "read-current"] and byte_revision(second.read_bytes()) in messages
        return edit("replacement-group", (first, second) if boundary == "stale" else (second,))

    provider.answer = answer
    cut_path = {"partial": first.name, "local": second.name}.get(boundary)
    cut_launcher = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
import time
from wairu.cli.main import main
from wairu.plugins.patch_files import _Target
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint

install = _Target.install
settle = DarwinEffectCheckpoint.settle
def install_one(self, *args, **options):
    install(self, *args, **options)
    if self.path.name == {cut_path!r}:
        Path({str(marker)!r}).touch()
        time.sleep(120)

async def settle_patch(self, receipt, result, **options):
    await settle(self, receipt, result, **options)
    if {boundary == 'post-hook'!r} and receipt['tool'] == 'patch_files':
        Path({str(marker)!r}).touch()
        await asyncio.sleep(120)

_Target.install = install_one
DarwinEffectCheckpoint.settle = settle_patch
main()
"""]

    def wait_for_cut(peer):
        while not marker.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
            time.sleep(0.025)
        assert marker.is_file() and peer.process.poll() is None
        peer.kill()

    async def socket_ready(host):
        async with ready_socket(host, socket_path, workspace):
            pass

    async def check_local_review(host, turn):
        async with ready_socket(host, socket_path, workspace) as client:
            assert await client.mixed_pending_approvals(turn) == []
            assert (await client.call("darwin.review.read", turn_id=turn))["review"] is None

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "TMPDIR"):
            monkeypatch.setenv(key, env[key])
        shared = boundary not in {"local", "post-hook"}
        profile.write_text(profile.read_text() + "repl_record_turns = true\n"
                           + f"repl_share_approvals = {str(shared).lower()}\n"
                           + ('repl_finish_on_verified_edits = ["first.txt", "second.txt"]\n' if boundary != "denied" else ""))
        hook_ledger = _capture_post_tool(tmp_path, workspace, profile) if boundary == "post-hook" else None
        options = ["--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "grouped-review"]
        original = [*([str(entry)] if shared else cut_launcher), *options]
        if boundary != "denied":
            original.extend(("--require-check", f"{shlex.quote(sys.executable)} -B ../verify.py"))
        with Peer(original, env, workspace, 60, tmp_path / "original.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Update both files and verify the result.\r")
            assert peer.terminal(b"/allow 1", b"The grouped writer is missing.") == b"/allow 1"
            peer.visible("first.txt", "second.txt", "+READY")
            status = _recorded_darwin_status(workspace, env, profile)
            turn = status["turn_id"]
            assert status["pending_approval"] == {"tool": "patch_files", "decision": "waiting"}
            if boundary == "local":
                with local_host(workspace, env["HOME"], socket_path,
                                command=(str(entry), "host")) as host:
                    asyncio.run(check_local_review(host, turn))
            if not shared:
                peer.send(b"/allow 1\r")
                wait_for_cut(peer)
            else:
                peer.kill()
        if shared:
            with local_host(workspace, env["HOME"], socket_path, command=(str(entry), "host")) as host:
                asyncio.run(socket_ready(host))
                command = ("turn", "review", turn, "--socket", str(socket_path))
                view = json.loads(invoke(workspace, env, profile, *command).stdout)["review"]
                assert view["decision"] == "waiting" and [file["path"] for file in view["files"]] == [first.name, second.name]
                assert view["diff"].count("+READY") == 2
                review_id = view["review_id"]
                decision = invoke(workspace, env, profile, *command, "--deny" if boundary == "denied" else "--approve", review_id)
                assert decision.returncode == 0, decision.stderr
                assert json.loads(decision.stdout)["approved"] == (boundary != "denied")
        if boundary == "partial":
            with Peer([*cut_launcher, *options], env, workspace, 60, tmp_path / "partial.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                wait_for_cut(peer)
            assert first.read_text() == "READY\n" and second.read_text() == "BEFORE\n"
        if boundary == "stale":
            second.write_text("BEFORE\n" + note)
        if boundary == "local":
            profile.write_text(profile.read_text() + "repl_grouped_patches = false\n")
        if hook_ledger is not None:
            inspect = _recorded_darwin_status(workspace, env, profile)
            assert inspect["due_local_post_tool_hook"]["tool"] == "patch_files"
            assert not hook_ledger.exists()
        first_mtime = first.stat().st_mtime_ns
        assert len(provider.requests) == 2 and not verified.exists()
        with Peer([str(entry), *options], env, workspace, 70, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn\r")
            if boundary == "denied":
                assert peer.terminal(b"/allow 1", denied) == denied
            else:
                peer.terminal(b"/allow 1")
                if boundary in {"partial", "stale"}:
                    assert calls == ["original-group", "read-current", "replacement-group"]
                    assert not verified.exists()
                    peer.send(b"/allow 1\r")
                    peer.terminal(b"/allow 2")
                peer.terminal(b"verify.py")
                attempts = len(provider.requests)
                peer.send(b"/allow 2\r" if boundary in {"partial", "stale"} else b"/allow 1\r")
                assert peer.terminal(completed, b"Could not save the Darwin verifier receipt.") == completed
                assert len(provider.requests) == attempts
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not provider.failures, provider.failures
        final = _recorded_darwin_status(workspace, env, profile)
        assert final["state"] == "completed"
        assert final["native_effects_count"] == {"partial": 2, "stale": 1, "denied": 0, "local": 1, "post-hook": 1}[boundary]
        if boundary == "denied":
            assert first.read_text() == second.read_text() == "BEFORE\n"
            assert not verified.exists()
        else:
            assert verified.read_text() == "pass\n" and final["required_check"]["status"] == "passed"
            assert first.read_text() == "READY\n" and second.read_text() == "READY\n" + note
        if boundary in {"local", "partial", "post-hook"}:
            assert first.stat().st_mtime_ns == first_mtime
        if boundary == "stale":
            assert final["last_stale_file_review"]["previous_decision"] == "approved"
        if hook_ledger is not None:
            summaries = [json.loads(line) for line in hook_ledger.read_text().splitlines()]
            assert [row["tool"] for row in summaries] == ["patch_files", "run_command"]
            assert all(row["success"] for row in summaries)

        inspected = invoke(workspace, env, profile, "turn", "diff", turn, "--operation", "1", "--json")
        assert inspected.returncode == 0, inspected.stderr
        history = json.loads(inspected.stdout)
        selected = history["selected"]
        assert selected["reviewed_diff"].count("+READY") == 2
        assert selected["state"] == {
            "partial": "patch stopped", "stale": "stale target", "denied": "denied",
            "local": "post-images observed", "post-hook": "applied",
        }[boundary]
        if boundary in {"local", "partial"}:
            async def shared_diff(host):
                async with ready_socket(host, socket_path, workspace) as client:
                    return await client.turn_diff(turn, operation=1 if shared else None)

            with local_host(workspace, env["HOME"], socket_path, "--read-only", command=(str(entry), "host")) as host:
                attached = asyncio.run(shared_diff(host))
                assert attached == (history if shared else {**history, "operations": [], "selected": None})
            second_mtime = second.stat().st_mtime_ns
            with Peer([str(entry), *options], env, workspace, 70, tmp_path / "undo.log", screen=True) as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/diff {turn} --operation 1\r".encode())
                peer.terminal(b"u undo preview")
                peer.send(b"u")
                peer.terminal(b"a applies undo")
                if boundary == "local":
                    second.write_text("NEW OWNER EDIT\n")
                    peer.send(b"a")
                    peer.terminal(b"Run the preview again.")
                    assert first.read_text() == "READY\n" and second.read_text() == "NEW OWNER EDIT\n"
                    second.write_text("READY\n")
                    peer.send(b"u")
                    peer.terminal(b"a applies undo")
                peer.send(b"a")
                peer.terminal(b"Restored the selected patch.")
                peer.send(b"\x1b")
                peer.terminal(b"u undo preview")
                peer.send(b"\x1b")
                peer.visible("Enter sends")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert first.read_text() == "BEFORE\n"
            if boundary == "partial":
                assert second.read_text() == "READY\n" and second.stat().st_mtime_ns == second_mtime
            else:
                assert second.read_text() == "BEFORE\n"
            assert json.loads(invoke(workspace, env, profile, "turn", "diff", turn,
                                     "--operation", "1", "--json").stdout) == history


def test_avui_undoes_a_single_recorded_darwin_edit_after_reopening(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_bytes(b"ORIGINAL\r\n")
    provider = Script()

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Apply the exact candidate edit.\n2. Report the change."
        if len(provider.requests) == 2:
            return "single-edit", "patch_file", {"path": source.name, "old_string": "ORIGINAL", "new_string": "REVIEWED"}
        return "Final Answer: The single edit is complete."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\n")
        command = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "single-edit-undo"]
        with Peer(command, env, workspace, 50, tmp_path / "owner.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Apply a single exact edit to the candidate.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"The single edit is complete.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        turn = _recorded_darwin_status(workspace, env, profile)["turn_id"]
        assert not provider.failures and source.read_bytes() == b"REVIEWED\r\n"

    with Peer(command, env, workspace, 50, tmp_path / "undo.log", screen=True) as peer:
        peer.terminal(b"Enter sends")
        peer.send(f"/diff {turn}\r".encode())
        peer.terminal(b"u undo preview")
        peer.send(b"u")
        peer.terminal(b"a applies undo")
        peer.send(b"a")
        peer.terminal(b"Restored the selected edit.")
        assert source.read_bytes() == b"ORIGINAL\r\n"
        peer.kill()


@pytest.mark.parametrize("boundary", ["live", "lost-decision-reply", "opposing-decision"])
@pytest.mark.parametrize("mixed", [False, True], ids=["source", "mixed"])
def test_avui_attaches_to_a_shared_darwin_review(tmp_path, monkeypatch, boundary, mixed):
    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    source.write_text("BEFORE\n")
    secondary = workspace / "notes.txt"
    secondary.write_text("ORIGINAL\n")
    provider = Script()
    socket_path, readonly = tmp_path / "host.sock", tmp_path / "readonly.sock"
    cut_listener = boundary == "lost-decision-reply"
    opposing = boundary == "opposing-decision"
    approved = not opposing or not mixed
    decision_traffic = workspace / "decision-traffic.jsonl"
    release_decision = workspace / "release-decision"

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Apply the approved fixture edit.\n2. Report its outcome."
        if len(provider.requests) == 2:
            if mixed:
                from wairu.plugins.text_edits import byte_revision

                return "native-edit", "patch_files", {"files": [
                    {"path": path.name, "expected_revision": byte_revision(path.read_bytes()),
                     "edits": [{"old": before, "new": after}]}
                    for path, before, after in ((source, "BEFORE", "AFTER"), (secondary, "ORIGINAL", "UPDATED"))
                ]}
            return "native-edit", "patch_file", {"path": source.name, "old_string": "BEFORE", "new_string": "AFTER"}
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        return "Final Answer: The attached review settled."

    provider.answer = answer
    launcher = (str(entry), "host")
    if cut_listener or opposing:
        launcher = (sys.executable, "-B", "-c", """
import json
import os
import sys
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

boundary = sys.argv.pop(1)
reply = HostConnection.reply
def cut_decision_reply(self, frame):
    request = json.loads(frame)
    if request.get("method") != "darwin.review.decide":
        return reply(self, frame)
    if boundary == "opposing-decision":
        with Path("decision-traffic.jsonl").open("a") as audit:
            audit.write(json.dumps(request["params"]) + "\\n")
        deadline = time.monotonic() + 15
        while not Path("release-decision").exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        raise ConnectionResetError("Fixture closes after the owner decides")
    result = reply(self, frame)
    if "result" in json.loads(result):
        os._exit(0)
    return result
HostConnection.reply = cut_decision_reply
main()
""", boundary, "host")

    async def page(process, path, turn, **options):
        async with ready_socket(process, path, workspace) as client:
            return await client.call("darwin.turn.follow", turn_id=turn, **options)

    async def mixed_reviews(process, path, anchor):
        async with ready_socket(process, path, workspace) as client:
            return await client.mixed_pending_approvals(anchor)

    async def reject_foreign_anchor(process, anchor):
        from wairu.host.protocol import HostError

        async with ready_socket(process, socket_path, workspace) as client:
            with pytest.raises(HostError) as refused:
                await client.mixed_pending_approvals(anchor)
            assert refused.value.error["code"] == "not_found"

    async def mixed_closing(process, turn):
        async with ready_socket(process, socket_path, workspace) as client:
            rows = [row async for page in client.conversation_pages(anchor, include_darwin=True)
                    for row in page["records"] if row["kind"] == "turn.closed" and row["turn_id"] == turn]
            [reply] = rows
            return reply["position"]

    with replacement.serve(provider) as endpoint, ExitStack() as resources:
        env, profile = profile_for(tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "TMPDIR"):
            monkeypatch.setenv(key, env[key])
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_share_approvals = true\n"
                           + ("repl_grouped_patches = true\n" if mixed else ""))
        if mixed:
            from tests.unit.test_session_history import add_turn
            from wairu.sessions.journal import SessionJournal

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            anchor = add_turn(journal, "shared-darwin-avui", "Earlier Lite instruction.", "Earlier Lite answer.",
                              workspace=str(workspace))
            foreign = add_turn(journal, "shared-darwin-avui", "Foreign instruction.", "Foreign answer.",
                               workspace=str(tmp_path))

        owner_command = [str(entry), "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                         "--session", "shared-darwin-avui"]
        host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=launcher))
        owner = resources.enter_context(Peer(owner_command, env, workspace, 60, tmp_path / "owner.log"))
        owner.terminal(b"Enter sends")
        owner.send(b"Apply the exact fixture edit and report its outcome.\r")
        owner.terminal(b"/allow 1")
        [row] = [row for row in json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                 if row.get("engine") == "darwin"]
        turn_id = row["id"]
        first = asyncio.run(page(host, socket_path, turn_id, after=0, limit=2))
        assert first["has_more"] and first["review"] is None
        following = asyncio.run(page(host, socket_path, turn_id, after=first["next_after"]))
        review_at = following["review"]["seq"]
        assert following["owner_active"] and "+AFTER" not in json.dumps(following)

        if mixed:
            asyncio.run(reject_foreign_anchor(host, foreign))
            [header] = asyncio.run(mixed_reviews(host, socket_path, anchor))
            assert header["engine"] == "darwin" and header["turn_id"] == turn_id
            assert header["position"] > header["seq"] == review_at
            assert header["request_id"] == following["review"]["request_id"] and "+AFTER" not in json.dumps(header)
        attach = [str(entry), "turn", "attach", anchor if mixed else turn_id]
        if mixed:
            attach += ["--conversation", "--include-darwin"]
        attach += ["--socket"]
        companion_env = {**env, "XDG_DATA_HOME": str(tmp_path / "companion-data")}
        if cut_listener:
            owner.kill()
        elif not opposing:
            with local_host(workspace, env["HOME"], readonly, "--read-only",
                            command=(str(entry), "host")) as listener:
                asyncio.run(page(listener, readonly, turn_id))
                with Peer([*attach, str(readonly)], companion_env, workspace, 40, tmp_path / "readonly.log",
                          screen=True) as viewer:
                    viewer.terminal(b"Approval waiting")
                    viewer.send(b"\x1br")
                    viewer.visible("candidate.txt", "AFTER", "Tab details", "Read-only")
                    viewer.send(b"\t")
                    viewer.visible('"path": "candidate.txt"', "Tab diff", "Read-only")
                    viewer.send(b"\x1ba")
                    assert source.read_text() == "BEFORE\n"
                    viewer.kill()

        attachment = tmp_path / "attachment.log"
        with Peer([*attach, str(socket_path)], companion_env, workspace, 85, attachment, screen=True) as viewer:
            viewer.terminal(b"Approval waiting")
            if b"Apply the exact fixture edit" not in attachment.read_bytes():
                viewer.terminal(b"Apply the exact fixture edit")
            viewer.send(b"\x1br")
            viewer.visible("candidate.txt", "AFTER", "Tab details", "Alt+A allow")
            if mixed:
                viewer.send(b"\x1b[C")
                viewer.visible("hunk 2/2", "notes.txt", "UPDATED", "Alt+A allow")
            viewer.send(b"\x1bd" if opposing and approved else b"\x1ba")
            if opposing:
                deadline = time.monotonic() + 10
                while not decision_traffic.is_file() or not decision_traffic.stat().st_size:
                    assert time.monotonic() < deadline and host.poll() is None
                    time.sleep(0.02)
                assert source.read_text() == "BEFORE\n" and len(provider.requests) == 2
                owner.send(b"/allow 1\r" if approved else b"/deny 1\r")
                owner.terminal(b"The attached review settled.")
                release_decision.touch()
                confirmation = b"Approval confirmed" if approved else b"Denial confirmed"
                rejected = b"The recorded decision does not match the reviewed approval"
                assert viewer.terminal(confirmation, rejected) == confirmation
                viewer.terminal(b"a different decision was recorded")
                [attempted] = [json.loads(line) for line in decision_traffic.read_text().splitlines()]
                assert attempted == {"turn_id": turn_id, "review_id": following["review"]["request_id"],
                                     "approved": not approved}
            if cut_listener:
                assert host.wait(timeout=10) == 0
                viewer.terminal(b"Decision reply unavailable")
                with local_host(workspace, env["HOME"], socket_path, "--read-only",
                                command=(str(entry), "host")) as replacement_host:
                    resumed = asyncio.run(page(replacement_host, socket_path, turn_id, after=following["next_after"]))
                    assert all(event["seq"] > following["next_after"] for event in resumed["records"])
                    assert any(event.get("state") == "approved" and event.get("review_at") == review_at
                               for record in resumed["records"] for event in record["events"])
                    if mixed:
                        assert not asyncio.run(mixed_reviews(replacement_host, socket_path, anchor))
                    viewer.send(b"\x1ba")
                    viewer.terminal(b"Approval confirmed")
                assert source.read_text() == "BEFORE\n" and len(provider.requests) == 2
            elif not opposing:
                viewer.terminal(b"Decision recorded")
                owner.terminal(b"The attached review settled.")
                viewer.terminal(b"The attached review settled.")
                if mixed:
                    closing = asyncio.run(mixed_closing(host, turn_id))
                    coordinate = "position"
                else:
                    closing = asyncio.run(page(host, socket_path, turn_id))["through_seq"]
                    coordinate = "sequence"
                viewer.send(f"/text {closing}\r".encode())
                viewer.terminal(f"{coordinate} {closing}".encode())
                viewer.terminal(b"The attached review settled.")
                viewer.send(b"\x1b")
                viewer.terminal(f"/text {coordinate.upper()}".encode())
                viewer.send(b"/history\r")
                viewer.terminal(b"Open text at top")
                viewer.send(b"\x1b")
                viewer.terminal(f"/text {coordinate.upper()}".encode())
            if not cut_listener:
                owner.send(b"/quit\r")
                assert owner.process.wait(timeout=10) == 0
            viewer.send(b"/quit\r")
            assert viewer.process.wait(timeout=10) == 0

        if cut_listener:
            with Peer(owner_command, env, workspace, 40, tmp_path / "resumed.log") as successor:
                successor.terminal(b"Enter sends")
                successor.send(b"/resume-turn\r")
                marker = b"The attached review settled."
                assert successor.terminal(marker, b"/allow 1") == marker
                successor.send(b"/quit\r")
                assert successor.process.wait(timeout=10) == 0
        shown = invoke(workspace, env, profile, "turn", "show", turn_id, "--events")
        events = json.loads(shown.stdout)
        [decision] = [event for event in events if event["kind"] == "darwin.review.decided"]
        assert decision["body"] == {"approved": approved, "review_id": following["review"]["request_id"]}
        [closed] = [event["body"] for event in events if event["kind"] == "darwin.completed"]
        tool = "patch_files" if mixed else "patch_file"
        assert [(effect["tool"], effect["state"]) for effect in closed["native_effects"]] == (
            [(tool, "succeeded")] if approved else []
        )
        assert source.read_text() == ("AFTER\n" if approved else "BEFORE\n") and not provider.failures
        assert secondary.read_text() == ("UPDATED\n" if mixed and approved else "ORIGINAL\n")
        assert not (Path(companion_env["XDG_DATA_HOME"]) / "wairu" / "journal").exists()


@pytest.mark.parametrize("boundary", ["opening", "model"])
def test_avui_preserves_a_darwin_turn_on_operator_interrupt(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    entry = str(Path(sys.executable).with_name("wairu"))
    admission_barrier = tmp_path / "opening-saved"
    paused_opening = f"""\
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
original = DarwinRecording.open
async def park_after_open(self, *args, **kwargs):
    await original(self, *args, **kwargs)
    Path({str(admission_barrier)!r}).touch()
    await asyncio.Event().wait()
DarwinRecording.open = park_after_open
main()
"""
    provider = Script()
    dispatched, release = Event(), Event()
    decisions = []

    def drop_reply():
        dispatched.set()
        release.wait(COORDINATION_TERMINAL_TIMEOUT)
        return None

    def answer(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Examine the saved task.\n2. Report its result."
        decisions.append(body)
        if boundary == "model" and len(decisions) == 1:
            return drop_reply
        return "Final Answer: The interrupted Darwin turn recovered."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\n")
        args = ["--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                "--session", "interrupt-owner"]
        opening = [sys.executable, "-B", "-c", paused_opening] if boundary == "opening" else [entry]
        try:
            with Peer([*opening, *args], env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "opening.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Examine the saved task and report its result.\r")
                if boundary == "opening":
                    while not admission_barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                        time.sleep(0.025)
                    assert admission_barrier.exists(), "The admission checkpoint was not reached"
                else:
                    assert dispatched.wait(COORDINATION_TERMINAL_TIMEOUT)
                peer.send(b"\x03")
                saved = b"The turn is saved. Use /recovery"
                assert peer.terminal(saved, b"Turn cancelled") == saved
                stopped = _recorded_darwin_status(workspace, env, profile)
                assert stopped["state"] == "open" and stopped["last_operator_interrupt"] == stopped["through_seq"]
                assert stopped["pending_provider_at"] == (2 if boundary == "model" else None)
                assert len(provider.requests) == (2 if boundary == "model" else 0)
                peer.send(b"/quit\r")
                peer.terminal(b"\x1b[?1049l")
                assert peer.process.wait(timeout=12) == 0
        finally:
            release.set()

        turn = stopped["turn_id"]
        watch = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--json")
        receipts = [json.loads(line) for line in watch.stdout.splitlines()]
        [interrupted] = [row for row in receipts if {"type": "darwin.operator_interrupted"} in row.get("events", [])]
        assert interrupted["sequence"] == stopped["last_operator_interrupt"]
        timeline = json.loads(invoke(workspace, env, profile, "trace", "timeline", "--turn", turn).stdout)
        assert {"kind": "darwin.operator_interrupted", "sequence": interrupted["sequence"]} in timeline["events"]
        with Peer([entry, *args], env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"Last operator interruption recorded")
            peer.send(b"/resume-turn\r")
            if boundary == "model":
                peer.terminal(b"Darwin model attempt 2 is unconfirmed")
                assert len(provider.requests) == 2
                peer.send(b"/resume-turn --retry-provider-at 2\r")
            peer.terminal(b"The interrupted Darwin turn recovered.")
            peer.send(b"/quit\r")
            peer.terminal(b"\x1b[?1049l")
            assert peer.process.wait(timeout=12) == 0
        settled = _recorded_darwin_status(workspace, env, profile)
        assert settled["turn_id"] == turn and settled["state"] == "completed"
        assert settled["last_operator_interrupt"] == stopped["last_operator_interrupt"]
        assert len(provider.requests) == (3 if boundary == "model" else 2)
        assert not provider.failures
        if boundary == "model":
            assert len(decisions) == 2 and decisions[0] == decisions[1]


@pytest.mark.parametrize("boundary", [
    "provider-response", "waiting", "operator-waiting", "companion-waiting", "companion-mixed-waiting", "denied",
    "directory-changed", "admitted", "operator-admitted", "companion-admitted",
    "settled", "settled-success", "filtered-exit",
    "settled-post-hook", "skip-post-hook", "before-post-hook", "private-post-hook", "repeat-post-hook-cut",
    "settled-compiler", "live-compiler", "settled-compiler-tail",
])
def test_avui_recovers_ordinary_local_shell(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    companion_pause = boundary.startswith("companion-")
    mixed_pause = boundary == "companion-mixed-waiting"
    operator_stop = companion_pause or boundary.startswith("operator-")
    boundary = boundary.removeprefix("operator-").removeprefix("companion-").removeprefix("mixed-")
    skip_hook = boundary == "skip-post-hook"
    private_hook = boundary == "private-post-hook"
    repeat_cut = boundary == "repeat-post-hook-cut"
    due_hook = private_hook or repeat_cut or boundary == "before-post-hook"
    post_hook = skip_hook or due_hook or boundary == "settled-post-hook"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    barrier, ledger, guard_log = (tmp_path / name for name in ("cut", "runs", "guards"))
    release = tmp_path / "release-child"
    fixture = workspace / "job.py"
    secret_marker = "--token synthetic-credential-do-not-save"
    diagnostic = "RECOVERED_CHECK_FAILURE"
    compiler_tail = boundary == "settled-compiler-tail"
    traced_review = compiler_tail or boundary == "waiting"
    compiler = boundary in {"settled-compiler", "live-compiler", "settled-compiler-tail"}
    live_compiler = boundary == "live-compiler"
    if compiler:
        (workspace / "candidate.cpp").write_text("// outside page\n\nint main() {\nBROKEN_SOURCE_LINE\n}\n")
        diagnostic = "candidate.cpp:4:1: error: wrapped compiler failure\n  4 | BROKEN_SOURCE_LINE"
    if compiler_tail:
        (workspace / "private.cpp").touch()
        # The stdout prefix includes a credential-shaped string and a second
        # otherwise eligible location. Only the separate stderr hint may survive.
        wrapped_output = (
            f"print({secret_marker!r})\n"
            "print('private.cpp:3:1: error: private fixture\\n  3 | valid source')\n"
            "for i in range(128): print('build progress: compiling objects and preparing targets; ' * 5)\n"
            "for i in range(128): print('compiler progress: more messages from pending compilation; ' * 5, file=sys.stderr)\n"
            "print('BUILD_TAIL_VISIBLE', file=sys.stderr)\n"
        )
    else:
        wrapped_output = ""
    running_delay = ""
    if boundary == "admitted":
        running_delay = (
            f"import time\nPath({str(barrier)!r}).touch()\n"
            f"until = time.monotonic() + {25 if operator_stop else 8}\n"
            f"while not Path({str(release)!r}).exists() and time.monotonic() < until: time.sleep(0.025)\n"
        )
    fixture.write_text(
        "import sys\nfrom pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as file: print(Path.cwd(), file=file)\n"
        f"{running_delay}"
        f"print({(secret_marker if boundary == 'filtered-exit' or private_hook else diagnostic)!r}, file=sys.stderr)\n"
        f"{wrapped_output}"
        f"raise SystemExit({0 if boundary == 'settled-success' else 7})\n"
    )
    guard = tmp_path / "guard.py"
    guard.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "name = os.environ['WAIRU_TOOL_NAME']\n"
        "args = json.load(sys.stdin)\n"
        "observation = 'guard'\n"
        "if name == 'read_file_lines':\n"
        "    assert args == {'path': 'candidate.cpp', 'offset': 3, 'limit': 3}, args\n"
        "    observation = args['path']\n"
        f"with Path({str(guard_log)!r}).open('a') as file: print(observation, file=file)\n"
    )
    post_log = tmp_path / "post"
    post = tmp_path / "post.py"
    hook_input = tmp_path / "shell-hook-input"
    post.write_text(
        "import sys\nfrom pathlib import Path\n"
        f"with Path({str(post_log)!r}).open('a') as file: print('post', file=file)\n"
        f"Path({str(hook_input)!r}).write_text(sys.stdin.read())\n"
    )
    command = f"{shlex.quote(sys.executable)} -B job.py"
    arguments = {"command": command, "timeout": 30 if operator_stop else 11, "output_tail_lines": 2}
    condition = {
        "provider-response": 'bool(extra.get("pending_native_decision")) and "darwin_model_attempts" in extra',
        "denied": '(extra.get("pending_approval") or {}).get("decision") == "denied"',
        "settled": '(extra.get("darwin_effect") or {}).get("state") == "failed"',
        "settled-success": '(extra.get("darwin_effect") or {}).get("state") == "succeeded"',
        "filtered-exit": '(extra.get("darwin_effect") or {}).get("state") == "failed"',
        "settled-post-hook": 'bool(extra.get("pending_shell_observation"))',
        "before-post-hook": '(extra.get("darwin_effect") or {}).get("state") == "failed"',
        "private-post-hook": '(extra.get("darwin_effect") or {}).get("state") == "failed"',
        "repeat-post-hook-cut": '(extra.get("darwin_effect") or {}).get("state") == "failed"',
        "settled-compiler": 'bool(extra.get("pending_shell_observation"))',
        "settled-compiler-tail": 'bool(extra.get("pending_shell_observation"))',
    }.get(boundary)
    def cut_launcher(*, before_hook_settlement=False, after_checkpoint="False"):
        return [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
checkpoint = DarwinRecording.checkpoint
async def pause(self, *, extra, **kwargs):
    if ({before_hook_settlement!r} and self.extra.get("pending_tool_hook") == {{"phase": "post_tool", "tool": "run_command"}}
            and "pending_tool_hook" in extra and extra["pending_tool_hook"] is None):
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(35)
    await checkpoint(self, extra=extra, **kwargs)
    if {after_checkpoint}:
        Path({str(barrier)!r}).touch()
        await asyncio.sleep(35)
DarwinRecording.checkpoint = pause
main()
"""]
    first = (cut_launcher(before_hook_settlement=skip_hook, after_checkpoint=condition or "False")
             if condition or skip_hook else [str(entry)])
    provider = Script()
    proposals = []
    phases = []
    saved_exit = skip_hook or due_hook or boundary in {
        "settled", "settled-success", "filtered-exit", "settled-post-hook", "settled-compiler", "settled-compiler-tail",
    }

    def assert_saved_feedback(messages):
        assert "saved_shell_exit" in messages
        code = 0 if boundary == "settled-success" else 7
        assert re.search(r'\breturncode[\\"]+:\s*' + str(code) + r"\b", messages)
        assert (diagnostic.splitlines()[0] in messages) == (boundary != "filtered-exit" and not private_hook and not compiler_tail)
        if compiler_tail:
            assert "BUILD_TAIL_VISIBLE" in messages and "private.cpp" not in messages
        assert secret_marker not in messages

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            phases.append("plan")
            assert not proposals
            return "1. Run the requested local check.\n2. Report its observed outcome."
        if "You are a reflective AI agent" in messages:
            phases.append("reflect")
            if saved_exit and len(phases) == 3:
                assert_saved_feedback(messages)
            if compiler and len(phases) == 3:
                assert "suggested_reads" in messages and "source_read_guidance" in messages
                assert re.search(r"""\boffset['"\\]+:\s*3\b""", messages)
                assert re.search(r"""\blimit['"\\]+:\s*3\b""", messages)
                assert "outside page" not in messages
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        phases.append("think")
        if not proposals:
            proposals.append("native")
            return "shell-provider-call", "run_command", arguments
        if compiler:
            if proposals == ["native"]:
                proposals.append("read")
                return "numbered-read", "read_file_lines", {"path": "checkout/candidate.cpp", "offset": 3, "limit": 3}
            assert "read_path_resolution" in messages and "4|BROKEN_SOURCE_LINE" in messages
            assert "outside page" not in messages
            return "Final Answer: Shell turn settled."
        if saved_exit:
            if skip_hook or repeat_cut:
                assert "skipped an interrupted local post-tool hook" in messages
            if private_hook:
                assert "skipped a local post-tool hook that had not started" in messages
            if boundary != "settled" or proposals == ["native"]:
                assert_saved_feedback(messages)
            if boundary == "settled" and proposals == ["native"]:
                proposals.append("repeat")
                return "shell-output-retry", "run_command", {**arguments, "output_tail_lines": 20}
            if boundary == "settled":
                assert "already ran under the recovered turn" in messages
        return "Final Answer: Shell turn settled."

    provider.answer = answer
    with replacement.serve(provider) as endpoint, ExitStack() as observers:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_max_iterations = 6\n"
                           + ("repl_shared_pause = true\n" if companion_pause else "")
                           + ("repl_diagnostic_context_lines = 1\n" if compiler else "")
                           + ("repl_diagnostic_prefix_bytes = 2048\n" if compiler_tail else "")
                           + "\n[wairu.hooks]\npre_tool = "
                           + json.dumps([sys.executable, "-B", str(guard)]) + "\n"
                           + (f"post_tool = {json.dumps([sys.executable, '-B', str(post)])}\n"
                              if post_hook else ""))
        options = ["--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "shell-recovery"]
        if traced_review:
            options.extend(["--trace-dir", str(tmp_path / "trace")])
        timeout = COORDINATION_TERMINAL_TIMEOUT if operator_stop or post_hook else 50
        with Peer([*first, *options], env, workspace, timeout, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Run the requested ordinary local check once and report the outcome.\r")
            if boundary != "provider-response":
                peer.terminal(b"/allow 1")
                peer.terminal(b"working_directory")
                if boundary == "admitted" or saved_exit or live_compiler:
                    peer.send(b"/allow 1\r")
                elif boundary == "denied":
                    peer.send(b"/deny 1\r")
            if condition or skip_hook or boundary == "admitted":
                while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert barrier.is_file()
            if skip_hook:
                live = _recorded_darwin_status(workspace, env, profile)
                blocked = invoke(workspace, env, profile, "turn", "skip-hook", live["turn_id"],
                                 "--at", str(live["through_seq"]))
                assert blocked.returncode != 0 and "coordinator owns" in blocked.stderr
            if traced_review:
                from wairu.sessions.darwin_recording import latest_interactive_darwin

                with monkeypatch.context() as snapshot:
                    snapshot.chdir(workspace)
                    snapshot.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                    recorded = latest_interactive_darwin("shell-recovery")
                turn_id = recorded.writer.id
            if compiler_tail:
                receipt = recorded.extra["darwin_effect"]
                assert "BUILD_TAIL_VISIBLE" in receipt["shell_feedback"]["stderr"]
                assert diagnostic.splitlines()[0] not in receipt["shell_feedback"]["stderr"]
                assert receipt.get("compiler_locations") == [{"path": "candidate.cpp", "line": 4, "column": 1}]
                watch = observers.enter_context(Peer(
                    [str(entry), "turn", "watch", turn_id, "--json", "--recorded-captures"],
                    env, workspace, 100, tmp_path / "live-watch.log", rpc=True,
                ))
                watch.json_until(lambda row: row.get("state") == "active", "active Darwin lease")
            if live_compiler:
                peer.terminal(b"Shell turn settled.")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                assert phases[:3] == ["plan", "think", "reflect"]
                assert phases.count("reflect") == 1
                assert proposals == ["native", "read"] and not provider.failures
                assert ledger.read_text().splitlines() == [str(workspace)]
                assert guard_log.read_text().splitlines() == ["guard", "candidate.cpp"]
                return
            assert ledger.exists() == (boundary == "admitted" or saved_exit)
            assert guard_log.exists() == (boundary != "provider-response")
            if operator_stop:
                if companion_pause:
                    live = _recorded_darwin_status(workspace, env, profile)
                    if mixed_pause:
                        from tests.integration.test_companion_socket import local_host

                        pause_socket = tmp_path / "pause.sock"
                        listener = observers.enter_context(local_host(
                            workspace, env["HOME"], pause_socket,
                            command=(sys.executable, "-B", "-c", _CUT_CONTROL_REPLY, "turn.pause", "host"), env=env,
                        ))
                        attach = [str(entry), "turn", "attach", live["turn_id"], "--socket", str(pause_socket),
                                  "--conversation", "--include-darwin"]
                        follower_env = {**env, "XDG_DATA_HOME": str(tmp_path / "follower-data")}
                        with Peer(attach, follower_env, workspace, timeout, tmp_path / "pause.log", screen=True) as follower:
                            follower.visible("Ctrl+C or /pause")
                            follower.send(b"\x03")
                            assert listener.wait(timeout=10) == 72
                            follower.visible("Pause reply unavailable")
                            observers.enter_context(local_host(
                                workspace, env["HOME"], pause_socket, "--read-only", command=(str(entry), "host"), env=env,
                            ))
                            follower.visible("Mixed transcript connected", "repeat /pause")
                            follower.send(b"\x03")
                            follower.visible("Darwin turn paused")
                            follower.send(b"\x11")
                            assert follower.process.wait(timeout=10) == 0
                    else:
                        queued = invoke(workspace, env, profile, "turn", "pause", live["turn_id"], "--at", str(live["through_seq"]))
                        assert json.loads(queued.stdout)["state"] in {"queued", "paused"}
                    peer.terminal(b"Darwin turn paused. Use /recovery")
                else:
                    peer.send(b"/cancel\r" if boundary == "waiting" else b"\x03")
                    peer.terminal(b"The turn is saved. Use /recovery")
                stopped = _recorded_darwin_status(workspace, env, profile)
                interrupt_at = stopped["paused"]["sequence"] if companion_pause else stopped["last_operator_interrupt"]
                assert stopped["state"] == "open" and interrupt_at == stopped["through_seq"]
                assert stopped["pending_provider_at"] is None
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=12) == 0
            else:
                peer.kill()
            if boundary == "admitted":
                release.touch()
        if compiler_tail:
            watch.json_until(lambda row: row.get("state") == "idle", "Darwin lease after terminal death")
        before = len(provider.requests)
        assert proposals == ["native"] and before == 2
        if compiler:
            profile.write_text(profile.read_text().replace(
                "repl_diagnostic_context_lines = 1\n",
                "repl_diagnostic_context_lines = 7\nrepl_correct_read_prefixes = false\nrepl_diagnostic_read_hints = false\n",
            ).replace("repl_diagnostic_prefix_bytes = 2048\n", "repl_diagnostic_prefix_bytes = 0\n"))
        if boundary == "directory-changed":
            workspace.rename(tmp_path / "prior-checkout")
            workspace.mkdir()
        if due_hook:
            status = _recorded_darwin_status(workspace, env, profile)
            assert status["due_local_post_tool_hook"] == {
                "effect": status["effect"]["id"], "tool": "run_command", "has_saved_input": not private_hook,
            }
            assert "pending_tool_hook" not in status and not hook_input.exists()
            if private_hook:
                journal = Path(env["XDG_DATA_HOME"], "wairu/journal")
                assert all(secret_marker.encode() not in path.read_bytes() for path in journal.glob("sessions.sqlite3*"))
            if boundary == "before-post-hook":
                original_profile = profile.read_text()
                profile.write_text(original_profile.replace("[wairu.hooks]\n", "[wairu.hooks]\ntimeout = 17\n"))
                with Peer([str(entry), *options], env, workspace, timeout, tmp_path / "changed-hook.log") as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"The recorded Darwin persona or tool policy changed.")
                    assert not hook_input.exists() and len(provider.requests) == before
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
                profile.write_text(original_profile)
            if repeat_cut:
                effect_id = status["effect"]["id"]
                barrier.unlink()
                interrupted = cut_launcher(before_hook_settlement=True)
                with Peer([*interrupted, *options], env, workspace, timeout, tmp_path / "second-cut.log") as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(b"/resume-turn\r")
                    while not barrier.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                        time.sleep(0.025)
                    assert barrier.is_file() and hook_input.is_file()
                    peer.kill()
                assert len(provider.requests) == before
                status = _recorded_darwin_status(workspace, env, profile)
                assert status["skippable_post_tool_hook"] == {
                    "effect": effect_id, "tool": "run_command", "phase": "post_tool",
                }
        if skip_hook or repeat_cut:
            status = _recorded_darwin_status(workspace, env, profile)
            if skip_hook:
                assert status["skippable_post_tool_hook"] == {
                    "effect": status["effect"]["id"], "tool": "run_command", "phase": "post_tool",
                }
            args = ["turn", "skip-hook", status["turn_id"], "--at"]
            refused = invoke(workspace, env, profile, *args, str(status["through_seq"] - 1))
            assert refused.returncode != 0
            saved = invoke(workspace, env, profile, *args, str(status["through_seq"]))
            assert saved.returncode == 0, saved.stdout + saved.stderr
            assert json.loads(saved.stdout)["outcome"] == "unknown"
            repeated = invoke(workspace, env, profile, *args, str(status["through_seq"]))
            assert json.loads(repeated.stdout) == json.loads(saved.stdout)
            assert len(provider.requests) == before
        with Peer([str(entry), *options], env, workspace, timeout, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            if boundary == "provider-response":
                peer.terminal(b"Saved decision run_command from model attempt 2")
            elif boundary in ("waiting", "directory-changed", "denied"):
                peer.terminal(b"Saved proposal run_command")
            else:
                if not repeat_cut:
                    peer.terminal(b"Last native effect run_command")
                if saved_exit:
                    peer.terminal(b"Recorded shell result" if due_hook and not repeat_cut else b"Saved shell exit")
            if compiler_tail:
                peer.terminal(b"candidate.cpp:4:1")
                peer.send(b"/trace timeline\r")
                peer.terminal(b"Recorded shell result")
                peer.terminal(b"candidate.cpp:4:1")
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
                assert len(provider.requests) == before
            peer.send(b"/resume-turn\r")
            if boundary in ("provider-response", "waiting"):
                peer.terminal(b"/allow 1")
                peer.terminal(b"working_directory")
                assert len(provider.requests) == before and not ledger.exists()
                peer.send(b"/allow 1\r")
                peer.terminal(b"Shell turn settled.")
            elif boundary == "denied" or saved_exit:
                if private_hook:
                    peer.terminal(b"The saved post-tool hook input could not be retained")
                    assert len(provider.requests) == before and not post_log.exists()
                    cursor = f"{status['turn_id'][:8]}/{status['through_seq']}"
                    peer.send(f"/recovery skip-hook {cursor} --resume\r".encode())
                assert peer.terminal(b"Shell turn settled.", b"/allow 1") == b"Shell turn settled."
            else:
                marker = b"The saved shell review is stale" if boundary == "directory-changed" else b"has an unknown outcome"
                peer.terminal(marker)
                assert len(provider.requests) == before and (ledger.exists() == (boundary == "admitted"))
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not provider.failures
        if boundary == "waiting":
            args = ["turn", "watch", turn_id, "--recorded-captures", "--json", "--once"]
            output = subprocess.check_output([entry, *args], env=env, cwd=workspace, text=True, timeout=20)
            rows = [json.loads(line) for line in output.splitlines()]
            approvals = [row for row in rows if row["type"] == "watch.trace"
                         and row["trace"]["type"] == "approval.requested" and row["trace"]["tool"] == "run_command"]
            assert len(approvals) == 2 and len({row["capture"] for row in approvals}) == 2
            assert all(row["link"] == "verified" and row["model_call"] == 2 for row in approvals)
            [review_at] = {row["review_at"] for row in approvals}
            [started] = [row for row in rows if row["type"] == "watch.trace"
                         and row["trace"]["type"] == "effect.started"]
            assert started["link"] == "verified" and started["review_at"] == review_at < started["effect_at"]
            assert started["attempt_at"] < review_at and started["model_call"] == 2
            assert "job.py" not in output
            timeline = json.loads(subprocess.check_output(
                [entry, "trace", "timeline", "--turn", turn_id], env=env, cwd=workspace, text=True, timeout=20,
            ))
            [original, resumed] = [row["tool_calls"][0]["journal"] for row in timeline["captures"]]
            assert original["review_at"] == resumed["review_at"] == review_at
            assert original["model_call"] == resumed["model_call"] == 2
            assert "effect_at" not in original and resumed["effect_at"] == started["effect_at"]
        if compiler_tail:
            watch.json_until(lambda row: row.get("state") == "closed", "durable Darwin completion")
            remaining, _ = watch.process.communicate(timeout=10)
            assert watch.process.returncode == 0
            watch_log = tmp_path / "live-watch.log"
            with watch_log.open("ab") as file:
                file.write(remaining)
            output = watch_log.read_text()
            seen = [json.loads(line) for line in output.splitlines()]
            [exit_frame] = [event for row in seen for event in row.get("events", ())
                            if event["type"] == "darwin.shell_exit"]
            assert exit_frame["shell_exit"]["compiler_locations"] == receipt["compiler_locations"]
            assert any(row.get("link") == "verified" and row.get("model_call", 0) > 2
                       for row in seen if row["type"] == "watch.trace")
            assert [row["state"] for row in seen if row["type"] == "watch.state"][:2] == ["active", "idle"]
            assert all(text not in output for text in (secret_marker, "private.cpp", "BUILD_TAIL_VISIBLE", "job.py"))

            def cli(*args):
                return subprocess.check_output([entry, *args], env=env, cwd=workspace, text=True, timeout=20)

            summary = json.loads(cli("turn", "show", turn_id))
            timeline = cli("trace", "timeline", "--turn", turn_id)
            report = json.loads(timeline)
            [observed] = [row for row in report["events"] if row["kind"] == "darwin.shell_exit"]
            assert observed["recovered"] and observed["sequence"] == observed["shell_exit"]["sequence"]
            assert observed["shell_exit"] == summary["last_shell_exit"]
            assert observed["shell_exit"]["compiler_locations"] == receipt["compiler_locations"]
            assert observed["shell_exit"]["exit_code"] == 7 and not observed["shell_exit"]["timed_out"]
            cursor_frames = [json.loads(line) for line in cli(
                "turn", "watch", turn_id, "--after", str(observed["sequence"]), "--once", "--json",
            ).splitlines()]
            assert all(row["sequence"] > observed["sequence"] for row in cursor_frames if row["type"] == "receipt")
            assert not any(frame["type"] == "darwin.shell_exit" for row in cursor_frames for frame in row.get("events", ()))
            assert not any(value in timeline for value in (secret_marker, "private.cpp", "BUILD_TAIL_VISIBLE", "job.py"))
            source = next((tmp_path / "trace").glob("*.jsonl"))
            shared = tmp_path / "shared.jsonl"
            cli("trace", "export", str(source), "--profile", "shareable", "--output", str(shared))
            assert "candidate.cpp" not in shared.read_text()
    if boundary == "settled":
        assert proposals == ["native", "repeat"]
    if saved_exit:
        assert phases[:3] == ["plan", "think", "think" if boundary == "settled-success" else "reflect"]
    assert guard_log.read_text().splitlines() == (["guard", "candidate.cpp"] if compiler else ["guard"])
    if compiler:
        assert proposals == ["native", "read"]
        assert phases.count("reflect") == 1
    if private_hook:
        assert not post_log.exists() and not hook_input.exists()
        assert _recorded_darwin_status(workspace, env, profile)["last_skipped_post_tool_hook"]["outcome"] == "not_run"
    elif post_hook:
        assert post_log.read_text().splitlines() == ["post"]
        if due_hook:
            summary = json.loads(hook_input.read_text())
            assert summary["tool"] == "run_command" and not summary["success"] and summary["error"] is None
            result = json.loads(summary["result"])
            assert result["returncode"] == 7 and diagnostic in result["stderr"]
    if boundary in ("provider-response", "waiting", "admitted") or saved_exit:
        assert ledger.read_text().splitlines() == [str(workspace)]
    else:
        assert not ledger.exists()


@pytest.mark.parametrize("tool", ["read_file_lines", "read_file_ranges"])
def test_avui_restores_a_saved_darwin_read_after_the_source_changes(tmp_path, monkeypatch, tool):
    import tempfile

    from tests.integration.test_companion_socket import local_host, ready_socket
    from wairu.host.protocol import TURN_RECEIPT_DARWIN_READ_OUTPUT
    from wairu.sessions.conversation_index import conversation_positions
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_receipt

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "candidate.txt"
    original = "VALUES_FROM_ORIGINAL_REVISION"
    source.write_text(original + "\n", encoding="utf-8")
    marker = tmp_path / "act-returned"
    launcher = [sys.executable, "-B", "-c", f"""
import asyncio
from pathlib import Path
from llmcore.agents.cognitive.phases import cycle
from wairu.cli.main import main

act = cycle.act_phase
async def cut_after_act(*args, **kwargs):
    output = await act(*args, **kwargs)
    if kwargs["act_input"].tool_call.name == {tool!r} and output.success:
        Path({str(marker)!r}).touch()
        await asyncio.sleep(60)
    return output

cycle.act_phase = cut_after_act
main()
"""]
    provider = Script()
    decisions = []
    final = "The original file observation was recovered."
    read = {"path": source.name, "offset": 1, "limit": 1}

    def answer(body):
        text = json.dumps(body["messages"])
        assert "VALUES_FROM_CHANGED_REVISION" not in text
        if "strategic planning agent" in text:
            decisions.append("plan")
            return "1. Inspect the selected file.\n2. Report its contents."
        if not decisions or decisions[-1] == "plan":
            assert tool in {item["function"]["name"] for item in body.get("tools", ())}
            decisions.append("read")
            return "first-read", tool, read if tool == "read_file_lines" else {"ranges": [read]}
        assert original in text and f"Executed {tool}" in text
        decisions.append("answer")
        return f"Final Answer: {final}"

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_read_observation_bytes = 4096\n")
        with profile.open("a") as configured:
            configured.write("\n[wairu.interactive]\nnext_motion = false\n")
            if tool == "read_file_ranges":
                configured.write("\n[wairu.plugins.files]\nbatch_reads = true\n")
        post = _capture_post_tool(tmp_path, workspace, profile)
        options = ["--config", str(profile), "run", "--engine", "darwin", "--session", "read-recovery",
                   "--tui-backend", "avui"]
        with Peer([*launcher, *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Read the candidate, then report.\r")
            while not marker.is_file() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                if select.select([peer.output], [], [], 0.025)[0] and peer.process.poll() is None:
                    peer.read("Darwin native read boundary")
            assert marker.is_file()
            peer.kill()

        status = _recorded_darwin_status(workspace, env, profile)
        assert status["state"] == "open" and status["iterations"] == 0
        pending = status["pending_read_observation"]
        assert pending["tool"] == tool and pending["iteration"] == 1 and pending["bytes"] > len(original)
        assert original not in json.dumps(status)
        assert decisions == ["plan", "read"]
        source.write_text("VALUES_FROM_CHANGED_REVISION\n", encoding="utf-8")
        profile.write_text(profile.read_text().replace("repl_read_observation_bytes = 4096",
                                                       "repl_read_observation_bytes = 0"))
        entry = Path(sys.executable).with_name("wairu")
        next_entry = entry.with_name("wairu-next")
        with Peer([str(next_entry), *options], env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                  tmp_path / "resumed.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(f"Saved {tool} result".encode())
            peer.send(b"/resume-turn\r")
            peer.terminal(final.encode())
            profile_reply = invoke(workspace, env, profile, "session", "tool-profile", "read-recovery")
            assert profile_reply.returncode == 0, profile_reply.stderr
            summary, = json.loads(profile_reply.stdout)["tools"]
            saved = summary["latest_numbered_output"]
            peer.send(f"/status tools {tool}\r".encode())
            peer.terminal(b"Saved file read")
            peer.send(f"/tools receipt {saved['receipt']} --turn {saved['turn_id']} --output\r".encode())
            peer.terminal(original.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        status = _recorded_darwin_status(workspace, env, profile)
        assert status["state"] == "completed" and status["iterations"] == 2
        assert "pending_read_observation" not in status
        assert decisions == ["plan", "read", "answer"] and not provider.failures
        assert [json.loads(line)["tool"] for line in post.read_text().splitlines()] == [tool]
        assert summary["tool"] == tool and summary["outcomes"] == {"succeeded": 1}
        assert summary["effect_to_result"]["measured"] == 0
        assert original not in profile_reply.stdout
        turn = status["turn_id"]
        watch = invoke(workspace, env, profile, "turn", "watch", turn, "--once", "--json")
        assert watch.returncode == 0, watch.stderr
        assert original not in watch.stdout
        frames = [json.loads(line) for line in watch.stdout.splitlines()]
        [committed] = [event for row in frames for event in row.get("events", ())
                       if event["type"] == "darwin.read_observation_committed"]
        assert committed["tool"] == tool and committed["iteration"] == 1
        [saved_at] = [row["sequence"] for row in frames if any(
            event["type"] == "darwin.read_observation_ready" for event in row.get("events", ())
        )]
        assert summary["latest_numbered_output"] == {"turn_id": turn, "receipt": saved_at}
        receipt = ["turn", "receipt", turn, str(saved_at)]
        metadata = invoke(workspace, env, profile, *receipt, "--json")
        assert metadata.returncode == 0, metadata.stderr
        assert json.loads(metadata.stdout)["numbered_output"] is True and original not in metadata.stdout
        plain = invoke(workspace, env, profile, *receipt, "--output", "--limit", "32")
        assert plain.returncode == 0 and "Next page" in plain.stdout and "--offset 32" in plain.stdout

        first = json.loads(invoke(workspace, env, profile, *receipt, "--output", "--limit", "32", "--json").stdout)
        second = json.loads(invoke(workspace, env, profile, *receipt, "--output", "--offset", "32", "--json").stdout)
        assert first["output"]["text_sha256"] == second["output"]["text_sha256"]
        text = first["output"]["text"] + second["output"]["text"]
        payload = json.loads(text)["result"]
        page = payload if tool == "read_file_lines" else payload["results"][0]
        assert page["lines"] == [f"1|{original}"]
        assert page["revision"] == "sha256:[REDACTED]"
        assert "VALUES_FROM_CHANGED_REVISION" not in text
        assert len(provider.requests) == 3

        if tool == "read_file_lines":
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            with journal.transaction() as db:
                selection, scope = conversation_positions(db, str(workspace), "read-recovery", include_darwin=True)
                position = db.execute(f"SELECT position FROM ({selection}) WHERE stream=? AND seq=?",
                                      (*scope, turn, saved_at)).fetchone()["position"]

            async def read_from_host(endpoint):
                command = (str(entry), "--config", str(profile), "host")
                with local_host(workspace, Path(env["HOME"]), endpoint, "--read-only", command=command, env=env) as process:
                    async with ready_socket(process, endpoint, workspace, request_timeout=10) as client:
                        assert TURN_RECEIPT_DARWIN_READ_OUTPUT in client.hello["capabilities"]
                        scoped = {"conversation": True, "include_darwin": True, "output": True}
                        start = await client.read_tool_receipt(turn, position, limit=32, **scoped)
                        end = await client.read_tool_receipt(turn, position, offset=32, expected=start, **scoped)
                        assert start["turn_id"] == end["turn_id"] == turn and end["receipt"] == saved_at
                        assert start["output"]["text"] + end["output"]["text"] == text

            with tempfile.TemporaryDirectory(prefix="source-host-") as directory:
                asyncio.run(read_from_host(Path(directory) / "host.sock"))

            classic = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--no-tui",
                       "--session", "read-recovery"]
            with Peer(classic, env, workspace, COORDINATION_TERMINAL_TIMEOUT,
                      tmp_path / "classic-source.log", dimensions=(24, 80)) as peer:
                peer.terminal(b"wairu [read-recovery]>")
                peer.send(b"/status tools read_file_lines\r")
                peer.terminal(b"Saved file read")
                peer.send(f"/tools receipt {saved_at} --turn {turn} --output\r".encode())
                peer.terminal(b"Historical numbered file read")
                peer.terminal(original.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert len(provider.requests) == 3

            with journal.transaction(write=True) as db:
                digest = db.execute("SELECT digest FROM events WHERE stream=? AND seq=?",
                                    (turn, saved_at)).fetchone()["digest"]
                db.execute("UPDATE events SET digest=? WHERE stream=? AND seq=?", ("0" * 64, turn, saved_at))
            try:
                with pytest.raises(ValueError, match="Darwin read observation receipt failed verification"):
                    read_tool_receipt(journal, str(workspace), saved_at, turn_id=turn, output=True)
            finally:
                with journal.transaction(write=True) as db:
                    db.execute("UPDATE events SET digest=? WHERE stream=? AND seq=?", (digest, turn, saved_at))

        usage = invoke(workspace, env, profile, "turn", "usage", turn, "--json")
        assert usage.returncode == 0, usage.stderr
        stages = json.loads(usage.stdout)["request_transitions"]["stages"]
        assert stages["model_to_tool"]["longest"]["to_sequence"] == saved_at
        assert stages["tool_to_request"]["longest"]["from_sequence"] == saved_at
        assert original not in usage.stdout
