"""Keep one approved shell process through detach, recovery and cancellation."""

import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_acp_recorded import EditorClient, _initialize, _messages, _new, _prompt, _wait_for_cut, acp
from tests.integration.test_process_jobs import PYTHON, settled, until
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import RETAIN_BYTES, JobError, ProcessJobs
from wairu.sessions.required_check import write_workspace_check
from wairu.sessions.tool_outcomes import tool_outcome_ok

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
PROFILE = "\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n"


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux Bubblewrap")
@pytest.mark.parametrize("supervised", [False, True], ids=["direct", "supervised"])
def test_recorded_workspace_shell_can_build_without_host_access(tmp_path, supervised):
    import wairu
    from benchmarks import replacement as fixture
    from wairu.sessions.workspace_shell import BWRAP

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "tool.txt").write_text("runtime available")
    outside = tmp_path / "outside.txt"
    outside.write_text("fixture private bytes")
    (workspace / "external-link").symlink_to(outside)
    if not BWRAP.is_file() or os.geteuid() == 0:
        pytest.skip("Workspace shell needs unprivileged Bubblewrap")
    probe = subprocess.run([str(BWRAP), "--unshare-user", "--disable-userns", "--unshare-net", "--ro-bind", "/", "/",
                            "--", "/usr/bin/true"], env={}, capture_output=True, timeout=8)
    if probe.returncode != 0:
        pytest.skip("Bubblewrap cannot create the workspace namespace on this host")

    (workspace / "verify_scope.py").write_text(
        "from pathlib import Path\nimport os, socket\n"
        f"assert Path.cwd() == Path({str(workspace)!r})\n"
        f"assert not Path({str(outside)!r}).exists() and not Path('external-link').exists()\n"
        f"runtime = Path({str(runtime / 'tool.txt')!r})\n"
        "assert runtime.read_text() == 'runtime available'\n"
        "try: runtime.write_text('unexpected')\n"
        "except OSError: pass\n"
        "else: raise AssertionError('runtime must be read only')\n"
        "assert 'WAIRU_TEST_PRIVATE_MARKER' not in os.environ\n"
        "assert {name for _, name in socket.if_nameindex()} == {'lo'}\n"
        "with Path('build-result').open('a') as file: file.write('one build\\n')\n"
        "print('Workspace build passed.')\n"
    )
    command = "/usr/bin/python3 -B verify_scope.py"

    class Model:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []

        def answer(self, body):
            if feedback := fixture.native_feedback(body["messages"], "workspace-verifier"):
                assert "Workspace build passed." in json.dumps(feedback)
                return "The isolated build passed."
            assert any("workspace sandbox" in tool["function"]["description"] for tool in body["tools"])
            return "workspace-verifier", "run_command", {"command": command}

    with fixture.serve(model := Model()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["WAIRU_TEST_PRIVATE_MARKER"] = "synthetic-value"
        config = Path(flags[1])
        with config.open("a") as out:
            out.write(f"\n[wairu.plugins.shell]\nisolation=\"workspace\"\nruntime_read_only=[{json.dumps(str(runtime))}]\n")
            if supervised:
                out.write(PROFILE)
        entry = Path(sys.executable).with_name("wairu")
        if not entry.is_file():
            pytest.skip("Requires the installed Wairu entry point")
        flags[flags.index("--output-format") + 1] = "jsonl"
        run = subprocess.run([str(entry), *flags], cwd=workspace, env=env, text=True, capture_output=True, timeout=55)
        assert run.returncode == 0, (run.stderr, model.failures)
        assert len(model.requests) == 2 and not model.failures
        [shell] = [row for row in map(json.loads, run.stdout.splitlines()) if row.get("type") == "tool.settled"]
        assert shell["executed"] and shell["exit_code"] == 0
        assert (workspace / "build-result").read_text() == "one build\n"
        assert outside.read_text() == "fixture private bytes" and (runtime / "tool.txt").read_text() == "runtime available"
        assert "fixture private bytes" not in json.dumps(model.requests)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux Bubblewrap")
def test_queued_workspace_shell_cannot_restart_as_a_host_command(tmp_path, monkeypatch):
    from wairu.sessions.workspace_shell import WorkspaceShell, WorkspaceShellError

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    shell = WorkspaceShell(())
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), workspace, "owner")
    calls = []
    monkeypatch.setattr(jobs, "_launch_supervisor", lambda job_id, **_: calls.append(job_id))
    turn = "e" * 32
    command = "printf ready"
    try:
        job = jobs.start_shell(command, workspace_shell=shell, foreground_turn=turn, defer_supervisor=True)["job_id"]
    except WorkspaceShellError as exc:
        pytest.skip(str(exc))
    with pytest.raises(JobError, match="differs from the queued command's shell"):
        jobs.resume_foreground(job, turn, command, allow_launch=True)
    assert not calls
    assert jobs.resume_foreground(job, turn, command, allow_launch=True, workspace_shell=shell) is False
    assert calls == [job]


async def test_editor_recovers_the_saved_shell_feedback_after_a_profile_change(plan_host):
    workspace, connect, model, transport, command, env = plan_host
    profile = Path(command[-1])
    configured = profile.read_text().replace('[wairu.protocol]\n', '[wairu.protocol]\noffload_shell_feedback=true\n')
    profile.write_text(configured)
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        "with Path('checks').open('a') as file: file.write('once\\n')\n"
        "print('START CHECK\\n' + 'x' * 8000 + 'hidden error' + 'y' * 8000 + '\\nEND CHECK')\n"
    )
    shell = shlex.join([PYTHON, "-B", "verify.py"])

    def answer(body):
        if feedback := transport.native_feedback(body["messages"], "verification"):
            [(kind, tool), (_, text, _)] = feedback
            assert (kind, tool) == ("call", "run_command")
            assert "START CHECK" in text and "END CHECK" in text and "Use read_tool_output with artifact" in text
            assert "hidden error" not in text and len(text) < 1100
            return "The editor build check settled."
        return "verification", "run_command", {"command": shell}

    model.answer = answer
    cut = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
write = CodingReceipts.add

async def hold_after_projection(self, kind, key, **body):
    await write(self, kind, key, **body)
    if kind == 'feedback.offloaded':
        Path('projection-ready').touch()
        await asyncio.Event().wait()

CodingReceipts.add = hold_after_projection
main()
"""
    editor = EditorClient(workspace)
    async with acp.spawn_agent_process(
        editor, sys.executable, "-B", "-c", cut, *command[1:], "acp", cwd=workspace, env=env, use_unstable_protocol=True,
    ) as (connection, process):
        session = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session, "Run the build check."))
        try:
            await _wait_for_cut(work, workspace / "projection-ready")
            assert len(model.requests) == 1 and len(editor.permissions) == 1
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    [row] = journal.streams(str(workspace), "coding")
    turn = CodingReceipts(journal, str(workspace), row["id"], parent=session)
    turn.load()
    [shell_call] = turn.status()["calls"]
    if sys.platform == "linux":
        assert shell_call["resource_usage"]["basis"] == "waited_children"
    [projection] = turn.offloaded_feedback.values()
    assert turn.opened["offload_shell_feedback"] and projection["original_bytes"] > 16000
    profile.write_text(configured.replace("offload_shell_feedback=true", "offload_shell_feedback=false"))

    reopened = EditorClient(workspace)
    async with connect(reopened) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session, "resume")
    assert result.stop_reason == "end_turn" and not reopened.permissions
    assert len(model.requests) == 2 and (workspace / "checks").read_text() == "once\n"
    turn.load()
    assert turn.closed and list(turn.offloaded_feedback.values()) == [projection]
    assert turn.status()["calls"] == [shell_call]
    from wairu.sessions.turn_usage import read_turn_usage

    feedback = read_turn_usage(journal, str(workspace), turn.id)["shell_feedback_offload"]
    assert feedback == {"steps": 1, "results": 1, "original_bytes": projection["original_bytes"],
                        "projected_bytes": projection["projected_bytes"],
                        "saved_bytes": projection["original_bytes"] - projection["projected_bytes"]}


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
async def test_editor_uses_supervised_readiness_exit_for_early_smoke(plan_host):
    workspace, connect, model, transport, command, _ = plan_host
    readiness, smoke, final = ("printf ready", "printf smoked", "printf verified")
    profile = Path(command[-1])
    settings = (
        "max_tool_rounds=6\nfinish_after_check=true\n"
        f"checkpoints=[{{after_rounds=3, ready_after={json.dumps(readiness)}, command={json.dumps(smoke)}}}]\n"
    )
    original = await asyncio.to_thread(profile.read_text)
    configured = original.replace('[wairu.protocol]\n', '[wairu.protocol]\n' + settings) + PROFILE
    await asyncio.to_thread(profile.write_text, configured)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    await asyncio.to_thread(write_workspace_check, journal, str(workspace), final, reserve_round=True)

    def answer(body):
        messages = body["messages"]
        functions = [tool["function"] for tool in body.get("tools") or ()]
        if transport.native_feedback(messages, "final"):
            assert not functions
            return "The supervised check passed."
        if transport.native_feedback(messages, "smoke"):
            assert any(function["name"] == "patch_file" for function in functions)
            return "final", "run_command", {"command": final}
        if transport.native_feedback(messages, "readiness"):
            [function] = functions
            assert function["parameters"]["properties"]["command"]["enum"] == [smoke]
            return "smoke", "run_command", {"command": smoke}
        assert any("configured readiness commands" in message.get("content", "") for message in messages)
        return "readiness", "run_command", {"command": readiness}

    model.answer = answer
    editor = EditorClient(workspace)
    async with connect(editor) as (connection, _):
        session = await _new(connection, workspace)
        result = await _prompt(connection, session, "Verify the ready application.", timeout=90)
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/requiredCheck"]["status"] == "passed"
    assert len(editor.permissions) == 3
    [row] = journal.streams(str(workspace), "coding")
    turn = CodingReceipts(journal, str(workspace), row["id"], parent=session)
    await asyncio.to_thread(turn.load)
    [check] = turn.status()["checkpoints"]
    readiness_result = turn.results[turn.call_key(0, "readiness")]
    assert turn.opened["version"] == 47 and check["step"] == 1 and check["after_rounds"] == 3
    assert check["ready_result_sequence"] == readiness_result["sequence"]
    assert "shell_completion" in readiness_result and "job_id" in readiness_result["result"]["result"]
    assert check["result"]["status"] == "passed"


@pytest.mark.parametrize("supervised", [False, True], ids=["pipe", "supervisor"])
def test_headless_shell_reports_bytes_before_the_command_exits(tmp_path, supervised):
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    release = workspace / "finish"
    script = (
        "import sys,time\nfrom pathlib import Path\n"
        "pages = bytearray(16 * 1024 * 1024)\n"
        "for offset in range(0, len(pages), 4096): pages[offset] = 1\n"
        "print('private-out', flush=True)\nprint('private-error', file=sys.stderr, flush=True)\n"
        "while not Path('finish').exists():\n"
        "    until = time.process_time() + .02\n"
        "    while time.process_time() < until: pass\n"
        "    time.sleep(.025)\n"
        "until = time.process_time() + .025\n"
        "while time.process_time() < until: pass\n"
        "print('final-output', flush=True)\n"
    )
    command = shlex.join([sys.executable, "-B", "-c", script]) + "; exit $?"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            if fixture.native_feedback(body["messages"], "shell-progress"):
                return "Build checked."
            return "shell-progress", "run_command", {"command": command, "timeout": 35}

    model = Model()
    capture = tmp_path / "events.jsonl"

    def frames():
        return [json.loads(line) for line in capture.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]

    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        flags[flags.index("--output-format") + 1] = "jsonl"
        trace_flag = flags.index("--trace-file")
        del flags[trace_flag:trace_flag + 2]
        if supervised:
            with Path(flags[1]).open("a") as profile:
                profile.write(PROFILE)
        with capture.open("wb") as output, subprocess.Popen(
            [str(entry), *flags], cwd=workspace, env=env, stdout=output, stderr=subprocess.PIPE,
        ) as process:
            try:
                def has_live_bytes():
                    return any(row["type"] == "tool.shell_progress" and row["stdout_bytes"] == 12
                               and row["stderr_bytes"] == 14 for row in frames())

                until(lambda: has_live_bytes() or process.poll() is not None)
                assert process.poll() is None and len(model.requests) == 1, (frames(), model.failures)
                assert not any(row["type"] == "tool.settled" for row in frames())
                [opened] = [row for row in frames() if row["type"] == "turn.opened"]
                code, expired, watched, error = fixture.invoke(
                    entry, ["turn", "watch", opened["turn_id"], "--once", "--json"], env, workspace, 20,
                )
                assert code == 0 and not expired, error
                events = [json.loads(line) for line in watched.splitlines()]
                assert events[-1]["state"] == "active"
                [checkpoint] = [row for row in events if row["type"] == "watch.tools"]
                [tool] = checkpoint["pending"]
                assert tool["name"] == "run_command" and tool["stage"] == "awaiting_result" and tool["stage_age_us"] >= 0
                if supervised:
                    assert tool["job_state"] == "running" and tool["output_basis"] == "retained"
                    assert (tool["stdout_bytes"], tool["stderr_bytes"]) == (12, 14)
                else:
                    assert "job_id" not in tool and "stdout_bytes" not in tool
                assert b"private-out" not in watched and b"private-error" not in watched
                if sys.platform == "linux":
                    def sampled_cpu():
                        return next((row for row in frames() if row.get("process_sample", {}).get("cpu_delta_us", 0) > 0), None)

                    until(lambda: sampled_cpu() or process.poll() is not None)
                    assert process.poll() is None
                    live = sampled_cpu()
                    assert (live["stdout_bytes"], live["stderr_bytes"]) == (12, 14)
                    sample = live["process_sample"]
                    assert sample["basis"] == "linux_proc_session" and sample["comparable_members"] >= 2
                    assert sample["members"] == sum(sample["states"].values())
                    assert sample["rss_sum_kib"] >= 16 * 1024 and sample["interval_ms"] >= 1000
                release.touch()
                assert process.wait(timeout=20) == 0, process.stderr.read()
            finally:
                release.touch()
                if process.poll() is None:
                    process.kill()

    rows = frames()
    [admission] = [row for row in rows if row["type"] == "tool.started"]
    [settlement] = [row for row in rows if row["type"] == "tool.settled"]
    progress = [row for row in rows if row["type"] == "tool.shell_progress"]
    assert progress and all(
        admission["seq"] < row["seq"] < settlement["seq"] and row["effect_at"] == admission["at"]
        and row["call_id"] == settlement["call_id"] and row["turn_id"] == admission["turn_id"]
        and row["output_basis"] == ("retained" if supervised else "received") and not row["replayed"]
        for row in progress
    )
    assert sorted(row["stdout_bytes"] for row in progress) == [row["stdout_bytes"] for row in progress]
    assert progress[-1]["stdout_bytes"] == 25 and progress[-1]["stderr_bytes"] == 14
    assert progress[-1]["state"] == ("exited" if supervised else "capture_ended")
    assert progress[-1].get("job_id") == settlement.get("job_id")
    assert all("resource_usage" not in row for row in progress[:-1])
    assert "process_sample" not in progress[-1]
    if sys.platform == "linux":
        usage = progress[-1]["resource_usage"]
        assert usage["basis"] == "waited_children"
        assert usage["user_cpu_us"] + usage["system_cpu_us"] >= 20_000
        assert usage["peak_child_rss_kib"] >= 16 * 1024
        code, expired, watched, error = fixture.invoke(
            entry, ["turn", "watch", admission["turn_id"], "--after", str(admission["at"]), "--once", "--json"],
            env, workspace, 20,
        )
        assert code == 0 and not expired, error
        [reopened] = [event for line in watched.splitlines() for event in json.loads(line).get("events", [])
                      if event["type"] == "tool.settled"]
        assert reopened["resource_usage"] == usage
        if supervised:
            code, expired, shown, error = fixture.invoke(
                entry, ["jobs", "show", settlement["job_id"]], env, workspace, 20,
            )
            assert code == 0 and not expired, error
        else:
            assert settlement["resource_usage"] == usage
    else:
        assert "resource_usage" not in progress[-1]
    assert len(model.requests) == 2 and not model.failures
    _, feedback = fixture.native_feedback(model.requests[-1]["body"]["messages"], "shell-progress")
    assert not any(name in feedback[1] for name in ("resource_usage", "waited_children", "process_sample"))
    assert not any(text in capture.read_text() for text in ("private-out", "private-error", "final-output"))


@pytest.mark.parametrize("lose_copy", [False, True], ids=["published-copy", "supervisor-fallback"])
def test_headless_resumes_a_supervised_output_artifact_without_the_jobs_plugin(tmp_path, lose_copy):
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    needle = "first failing assertion"
    prefix = "x" * (RETAIN_BYTES + 128) + "\n"
    expected = prefix + needle + "\nlast visible line\n"
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        "with Path('invocations').open('a') as record: record.write('once\\n')\n"
        f"print('x' * {RETAIN_BYTES + 128})\nprint({needle!r})\nprint('last visible line')\n"
    )
    command = shlex.join([sys.executable, "-B", "verify.py"])

    class Model:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []
            self.artifact = None
            self.snapshot_path = None

        def answer(self, body):
            if page := fixture.native_feedback(body["messages"], "log-page"):
                data = json.loads(page[-1][1])
                assert data["source_offset"] == len(expected) - RETAIN_BYTES
                assert data["match_start"] + data["source_offset"] == len(prefix)
                assert data["data"] == needle
                return "Recovered the hidden assertion."
            if shell := fixture.native_feedback(body["messages"], "supervised-shell"):
                feedback = shell[-1][1]
                assert "last visible line" in feedback and needle not in feedback
                assert all(tool["function"]["name"] != "read_job" for tool in body["tools"])
                self.artifact = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32}) for stdout", feedback)[1]
                if lose_copy:
                    self.snapshot_path.unlink()
                return "log-page", "read_tool_output", {"artifact_id": self.artifact, "find": needle, "limit": len(needle)}
            return "supervised-shell", "run_command", {"command": command, "output_tail_lines": 1}

    model = Model()
    cut = """
import asyncio
import json
from pathlib import Path
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def pause(self, kind, key, **kwargs):
    if kind == 'tool.result' and (artifact := kwargs['result'].get('output_artifacts', {}).get('stdout')):
        Path('snapshot-ready').write_text(json.dumps(artifact))
        await asyncio.Event().wait()
    await original(self, kind, key, **kwargs)

CodingReceipts.add = pause
next_main()
"""

    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        with Path(flags[1]).open("a") as profile:
            profile.write("\n[wairu.plugins.shell]\nmanaged_foreground=true\n")
        tool_allow = "run_command,read_tool_output"
        flags[flags.index("--allowed-tools") + 1] = tool_allow
        with subprocess.Popen([sys.executable, "-B", "-c", cut, *flags], cwd=workspace, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
            try:
                marker = workspace / "snapshot-ready"
                until(lambda: marker.is_file() or process.poll() is not None, seconds=40)
                assert process.poll() is None and len(model.requests) == 1, model.failures
                first_snapshot = json.loads(marker.read_text())
            finally:
                if process.poll() is None:
                    process.kill()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [row] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), row["id"])
        turn.load()
        assert not turn.results
        artifact_path = turn.output_directory / f"{first_snapshot['artifact_id']}.bin"
        model.snapshot_path = artifact_path
        published = artifact_path.stat()
        code, expired, stdout, stderr = fixture.invoke(
            entry, [*flags[:2], "--resume-turn", turn.id, "--output-format", "json", "--allowed-tools", tool_allow],
            env, workspace, 30,
        )
    assert code == 0 and not expired and not model.failures, (stdout, stderr, model.failures)
    assert json.loads(stdout)["response"] == "Recovered the hidden assertion." and len(model.requests) == 3
    assert (workspace / "invocations").read_text() == "once\n"
    turn.load()
    shell = turn.results[turn.call_key(0, "supervised-shell")]["result"]
    assert shell["output_artifacts"]["stdout"] == first_snapshot
    assert shell["result"]["job_id"] != model.artifact == first_snapshot["artifact_id"]
    if not lose_copy:
        assert artifact_path.stat().st_ino == published.st_ino
        assert artifact_path.read_bytes() == expected.encode()[-RETAIN_BYTES:]
        return
    start = len(prefix) - first_snapshot["source_offset"]
    _, page = turn.read_output(model.artifact, start, len(needle))
    assert page == needle.encode()
    assert not artifact_path.exists()

    jobs = ProcessJobs(journal, workspace, f"headless-{turn.id}")
    with jobs.journal.transaction(write=True) as db:
        db.execute("UPDATE local_job_bytes SET data=zeroblob(length(data)) WHERE job=? AND fd=1",
                   (shell["result"]["job_id"],))
    with pytest.raises(ValueError, match="bytes differ from their receipt"):
        turn.read_output(model.artifact, start, len(needle))


def test_headless_model_reports_wait_and_http_boundary_without_a_trace(tmp_path):
    from benchmarks import replacement as fixture
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from llmcore.routing.observations import StreamActivity

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    release = Event()
    prompt = "Private waiting fixture."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            assert release.wait(20)
            return "Finished waiting."

    model = Model()
    capture = tmp_path / "events.jsonl"
    watch_capture = tmp_path / "watch.jsonl"
    allow_prepare = tmp_path / "allow-context-preparation"
    launch = """
import asyncio
import runpy
import sys
from pathlib import Path
from llmcore.memory.manager import MemoryManager

allow_prepare = Path(sys.argv.pop(1))
prepare_context = MemoryManager.prepare_context

async def held_preparation(self, *args, **kwargs):
    while not allow_prepare.is_file():
        await asyncio.sleep(0.02)
    return await prepare_context(self, *args, **kwargs)

MemoryManager.prepare_context = held_preparation
entry = sys.argv.pop(1)
runpy.run_path(entry, run_name="__main__")
"""

    def frames(path=capture):
        return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]

    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="openrouter"',
        ).replace("[providers.deepseek]", "[providers.openrouter]"))
        common = [*flags[:2], "--output-format", "jsonl"]
        with capture.open("wb") as output, subprocess.Popen(
            [sys.executable, "-c", launch, str(allow_prepare), str(entry), *common,
             "--record-turn", "--max-tool-rounds", "0", "--model", f"openrouter:{fixture.MODEL}",
             "-p", prompt],
            cwd=workspace, env=env, stdout=output, stderr=subprocess.PIPE,
        ) as process:
            try:
                until(lambda: any(row["type"] == "model.progress" for row in frames()) or process.poll() is not None)
                assert process.poll() is None and not model.requests
                before_dispatch = [row for row in frames() if row["type"] == "model.progress"][-1]
                assert "dispatch_timing" not in before_dispatch and "http_state" not in before_dispatch
                allow_prepare.touch()

                def pending_exchange():
                    return any(row["type"] == "model.progress" and row.get("http_state") == "observed"
                               for row in frames())

                until(lambda: pending_exchange() or process.poll() is not None)
                assert process.poll() is None and len(model.requests) == 1, (frames(), model.failures)
                assert not any(row["type"] in ("response.delta", "model.settled") for row in frames())
                [opened] = [row for row in frames() if row["type"] == "turn.opened"]
                with watch_capture.open("wb") as watch_output, subprocess.Popen(
                    [str(entry), "turn", "watch", opened["turn_id"], "--json"], cwd=workspace, env=env,
                    stdout=watch_output, stderr=subprocess.PIPE,
                ) as watch:
                    try:
                        def watched_wait():
                            return any(row["type"] == "watch.model" and row.get("http_state") == "observed"
                                       and row["coordinator_active"] and row["instance"] == "openrouter"
                                       for row in frames(watch_capture))

                        until(lambda: watched_wait() or watch.poll() is not None)
                        assert watched_wait() and watch.poll() is None and process.poll() is None
                        assert not any(row["type"] == "response.delta" for row in frames())
                        release.set()
                        assert process.wait(timeout=15) == 0, process.stderr.read()
                        assert watch.wait(timeout=10) == 0, watch.stderr.read()
                    finally:
                        if watch.poll() is None:
                            watch.kill()
            finally:
                release.set()
                if process.poll() is None:
                    process.kill()

        rows = frames()
        [start] = [row for row in rows if row["type"] == "model.started"]
        [settled] = [row for row in rows if row["type"] == "model.settled"]
        progress = [row for row in rows if row["type"] == "model.progress"]
        assert progress[0]["state"] == "waiting" and progress[0]["elapsed_ms"] >= 1000
        assert progress[-1]["state"] == "wait_ended" and progress[-1]["provider_outcome"] == "returned"
        assert progress[-1]["status_code"] == 200 and progress[-1]["http_outcome"] in ("eof", "closed")
        if hasattr(AttemptContextPolicy, "stream_activity_observer"):
            activity = progress[-1]["stream_activity"]
            assert activity["text_chunks"] == activity["usage_chunks"] == 1
            assert activity["chunks"] == 2 and activity["latest_payload"] == "text"
        if hasattr(StreamActivity, "drained"):
            assert progress[-1]["activity"] == "settling_reply"
            drain = progress[-1]["stream_drain"]
            assert drain["at_ns"] <= drain["finish_ns"]
        prepared = next(row for row in progress if "http_transfer" in row)
        if hasattr(AttemptContextPolicy, "capture_preparation"):
            assert prepared["context_packing"]["estimated_budget"]["tool_schema_tokens"] >= 0
            assert prepared["context_packing"] == progress[-1]["context_packing"]
        else:
            assert "context_packing" not in prepared
        assert prepared["prepared_context"]["messages"] >= 2
        assert progress[-1]["prepared_context"] == prepared["prepared_context"]
        timing = prepared["dispatch_timing"]
        assert before_dispatch["elapsed_ms"] * 1_000_000 <= timing["resolved_ns"] <= timing["adapter_entered_ns"]
        assert progress[-1]["dispatch_timing"] == timing
        assert timing["adapter_entered_ns"] // 1_000_000 <= progress[-1]["first_visible_ms"]
        sent = prepared["http_transfer"]["request_bytes"]
        received = progress[-1]["http_transfer"]
        assert sent == received["request_bytes"] > 0 and received["response_bytes"] > 0
        assert received["response_fragments"] > 0 and received["headers_after_request_ns"] >= 0
        assert any(row.get("http_transfer", {}).get("request_bytes") == sent for row in frames(watch_capture))
        assert 1000 <= progress[-1]["first_visible_ms"] <= progress[-1]["elapsed_ms"]
        assert all(row["attempt_at"] == start["at"] and start["seq"] < row["seq"] < settled["seq"] for row in progress)
        assert prompt not in capture.read_text()
        watched = frames(watch_capture)
        assert any(row.get("dispatch_timing") == timing for row in watched)
        samples = [index for index, row in enumerate(watched) if row["type"] == "watch.model"
                   and row["attempt_at"] == start["at"] and row.get("provider_phase")]
        watch_settled = next(index for index, row in enumerate(watched) if row.get("sequence") == settled["at"])
        assert samples and max(samples) < watch_settled and watched[-1]["state"] == "closed"
        assert prompt not in watch_capture.read_text() and "Finished waiting." not in watch_capture.read_text()
        assert not (tmp_path / "trace.jsonl").exists()
        code, expired, stdout, stderr = fixture.invoke(
            entry, [*common, "--resume-turn", start["turn_id"]], env, workspace, 20,
        )
    assert code == 0 and not expired and not model.failures and len(model.requests) == 1, stderr
    assert not any(json.loads(line)["type"] == "model.progress" for line in stdout.splitlines())


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("action", [
    "pass", "detach", "recover", "recover_pipefail", "recover_tail", "recover_detach", "recover_hooks", "cancel",
    "deadline", "recover_deadline",
])
async def test_native_foreground_shell_survives_detach_or_recovers_original_result(plan_host, action, request):
    workspace, connect, model, transport, command, _ = plan_host
    return_after_recovery = {"recover", "recover_pipefail", "recover_tail", "recover_hooks"}
    if action == "recover_pipefail" and not os.access("/bin/bash", os.X_OK):
        pytest.skip("requires Bash at /bin/bash")
    request.addfinalizer((workspace / "finish").touch)
    profile = Path(command[-1])
    original = await asyncio.to_thread(profile.read_text)
    automatic = action in ("deadline", "recover_deadline")
    hooks = (
        'pre_tool="echo guard >> before-tool"\nrequire_pre_tool=true\npost_tool="touch after-tool"\n'
        if action == "recover_hooks" else ""
    )
    foreground_profile = original + hooks + PROFILE
    if action == "recover_pipefail":
        foreground_profile += "\n[wairu.plugins.shell]\npipefail=true\n"
    if automatic or action == "cancel":
        foreground_profile += "detach_after_seconds=3\n"
    await asyncio.to_thread(profile.write_text, foreground_profile)
    feedback = []
    exit_code = 0 if action == "pass" else 6
    code = (
        "import os,time\nfrom pathlib import Path\n"
        "with Path('invocations').open('a') as stream: stream.write(str(os.getpid())+'\\n')\n"
        "print('before detach', flush=True)\n"
        "while not Path('finish').exists(): time.sleep(.025)\n"
        f"print('after release', flush=True); raise SystemExit({exit_code})"
    )
    shell = f"{shlex.quote(PYTHON)} -c {shlex.quote(code)}"
    if action == "recover_pipefail":
        shell += " | tail -n 2"

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Managed foreground fixture"
        if exchange := transport.native_feedback(messages, "shell"):
            assert exchange[0] == ("call", "run_command")
            feedback.append(exchange[1][1])
            return "Acknowledged the shell result."
        options = {"output_tail_lines": 1} if action == "recover_tail" else {"timeout": 45}
        return "shell", "run_command", {"command": shell, **options}

    class JobEditor(EditorClient):
        def __init__(self, root):
            super().__init__(root)
            self.job = asyncio.Event()
            self.binding = None

        async def session_update(self, session_id, update, **kwargs):
            await super().session_update(session_id, update, **kwargs)
            meta = getattr(update, "field_meta", None) or {}
            if binding := meta.get("wairu.dev/job"):
                self.binding = binding
                self.job.set()

    model.answer = answer
    editor = JobEditor(workspace)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    preview = 1 if action == "recover_tail" else None
    await asyncio.to_thread(write_workspace_check, journal, str(workspace), shell, output_tail_lines=preview)
    host = HostService(journal, str(workspace))
    async with connect(editor) as (connection, process):
        session = await _new(connection, workspace, notices=True)
        work = asyncio.create_task(_prompt(connection, session, "Run the build and collect the result."))
        try:
            jobs = ProcessJobs(journal, workspace, session)
            await asyncio.to_thread(until, (workspace / "invocations").exists)
            [row] = await asyncio.to_thread(jobs.list)
            job, turn = row["id"], row["turn_id"]
            assert row["state"] == "running" and row["attachment"] == "foreground" and not work.done()
            assert len(editor.permissions) == 1 and editor.permissions[0].title == "run_command"

            await asyncio.wait_for(editor.job.wait(), timeout=5)
            assert editor.binding == {"id": job, "attachment": "foreground"}
            if action == "pass":
                await asyncio.to_thread((workspace / "finish").touch)
                assert (await work).field_meta["wairu.dev/requiredCheck"]["status"] == "passed"
            elif action == "detach":
                with pytest.raises(HostError) as read_only:
                    await asyncio.to_thread(HostService(journal, str(workspace), read_only=True).call,
                                            "job.detach", {"turn_id": turn, "job_id": job})
                assert read_only.value.error["code"] == "forbidden"
                args = {"anchor_turn_id": turn, "job_id": job}
                detached = await asyncio.to_thread(host.call, "job.detach", args)
                assert detached["job"]["attachment"] == "detached"
                assert (await asyncio.to_thread(host.call, "job.detach", args))["job"]["id"] == job
                assert (await work).stop_reason == "end_turn"
                assert json.loads(feedback[0])["status"] == "detached" and json.loads(feedback[0])["returncode"] is None
                assert (await asyncio.to_thread(jobs.inspect, job))["state"] == "running"
            elif action == "deadline":
                assert (await work).stop_reason == "end_turn"
                assert editor.binding == {"id": job, "attachment": "detached", "detach_reason": "foreground_deadline"}
                [reply] = feedback
                assert json.loads(reply)["detach_reason"] == "foreground_deadline"
                assert (await asyncio.to_thread(jobs.inspect, job))["state"] == "running"
            elif action == "cancel":
                await connection.cancel(session_id=session)
                result = await work
                assert result.stop_reason == "cancelled"
                assert (await asyncio.to_thread(settled, jobs, job))["state"] == "cancelled"
                assert not feedback
            else:
                process.kill()
                await process.wait()
                if action == "recover_deadline":
                    assert (await asyncio.to_thread(jobs.inspect, job))["attachment"] == "foreground"
        finally:
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    try:
        if action in return_after_recovery | {"recover_detach", "recover_deadline"}:
            if action == "recover_detach":
                detached = await asyncio.to_thread(host.call, "job.detach", {"turn_id": turn, "job_id": job})
                assert detached["job"]["attachment"] == "detached"
            if action == "recover_deadline":
                await asyncio.to_thread(profile.write_text, original + PROFILE)
                await asyncio.to_thread(until, lambda: jobs.inspect(job).get("detach_reason") == "foreground_deadline")
                await asyncio.to_thread(profile.write_text, foreground_profile)
            resumed = JobEditor(workspace)
            async with connect(resumed) as (connection, _):
                await _initialize(connection)
                await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                if action == "recover":
                    await asyncio.to_thread(until, lambda: jobs.inspect(job)["stdout_bytes"] > 0)
                    reply = await _prompt(connection, session, "/recovery")
                    view = reply.field_meta["wairu.dev/providerRecovery"]
                    [effect] = view["effects"]
                    assert not view["coordinator_active"] and effect["job_id"] == job
                    observation = effect["job_observation"]
                    assert observation["job_state"] == "running"
                    assert observation["attachment"] == "foreground" and observation["stdout_bytes"] == 14
                    assert "returncode" not in observation and "command" not in observation
                    companion = await asyncio.to_thread(
                        HostService(journal, str(workspace), read_only=True).call,
                        "turn.provider_retry.inspect", {"turn_id": turn},
                    )
                    stable = ("job_state", "attachment", "stdout_bytes", "stderr_bytes")
                    assert all(companion["effects"][0]["job_observation"][key] == observation[key] for key in stable)
                    assert f"Supervised shell job · {job} · running · foreground" in _messages(resumed, "agent_message_chunk")
                    assert not feedback and len((workspace / "invocations").read_text().splitlines()) == 1
                work = asyncio.create_task(_prompt(connection, session, "resume"))
                if action in return_after_recovery:
                    await asyncio.to_thread((workspace / "finish").touch)
                assert (await work).stop_reason == "end_turn"
            assert not resumed.permissions
            [reply] = feedback
            if action in return_after_recovery:
                assert f"Job ID: {job}" in reply and "Exit code: 6" in reply and "after release" in reply
                if action == "recover_tail":
                    assert "before detach" not in reply and "Use read_tool_output with artifact" in reply
                    assert (await asyncio.to_thread(jobs.read, job, "stdout", 0, 4096))[1] == b"before detach\nafter release\n"
            else:
                assert json.loads(reply)["job_id"] == job and json.loads(reply)["returncode"] is None
                assert (await asyncio.to_thread(jobs.inspect, job))["state"] == "running"
                if automatic:
                    assert json.loads(reply)["detach_reason"] == "foreground_deadline"
                    assert resumed.binding == {"id": job, "attachment": "detached", "detach_reason": "foreground_deadline"}
    finally:
        await asyncio.to_thread((workspace / "finish").touch)
    final = await asyncio.to_thread(settled, jobs, job)
    assert final["returncode"] == (None if action == "cancel" else exit_code)
    assert len((workspace / "invocations").read_text().splitlines()) == 1
    receipts = CodingReceipts(journal, str(workspace), turn, parent=session)
    await asyncio.to_thread(receipts.load)
    [original_effect] = receipts.effects.values()
    assert original_effect["proof"] == {"foreground_job": job}
    if action in return_after_recovery | {"pass"}:
        check = receipts.closed["required_check"]
        [saved] = receipts.results.values()
        assert check["status"] == ("passed" if action == "pass" else "failed")
        assert check["exit_code"] == exit_code and check["result_sequence"] == saved["sequence"]
        assert check.get("output_tail_lines") == preview
        if action == "recover_tail":
            [artifact] = [record["artifact_id"] for record in receipts.output_records()]
            expected = b"before detach\nafter release\n"
            assert receipts.read_output(artifact, 0, 4096)[1] == expected
            (receipts.output_directory / f"{artifact}.bin").unlink()
            owner_read = CodingReceipts(journal, str(workspace), turn)
            owner_read.load()
            assert owner_read.read_output(artifact, 0, 4096)[1] == expected
        if action == "recover_hooks":
            assert (workspace / "before-tool").read_text() == "guard\n"
            assert not (workspace / "after-tool").exists()
    if action in ("detach", "recover_detach", "deadline", "recover_deadline"):
        [result] = receipts.results.values()
        payload = result["result"]["result"]
        assert payload["job_id"] == job and payload["returncode"] is None
        assert payload.get("detach_reason") == ("foreground_deadline" if automatic else None)
        assert receipts.closed["required_check"]["status"] == "unconfirmed"
        assert "shell_completion" not in result
        assert not tool_outcome_ok("run_command", result["result"])
        assert (await asyncio.to_thread(jobs.read, job, "stdout", 0, 4096))[1] == b"before detach\nafter release\n"


def test_detach_and_foreground_stop_compete_for_the_same_job(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owned")
    other = ProcessJobs(journal, tmp_path, "different")
    turn = "a" * 32
    command = [PYTHON, "-c", "import time; time.sleep(60)"]
    job = jobs.start(command, foreground_turn=turn)["job_id"]
    try:
        with pytest.raises(JobError):
            other.detach(job)
        assert jobs.detach(job)["attachment"] == "detached"
        assert jobs.stop(job, foreground_turn=turn)["state"] in ("queued", "running")
        assert jobs.stop(job)["id"] == job
        assert settled(jobs, job)["state"] == "cancelled"
    finally:
        jobs.stop(job)
    stopped = jobs.start(command, foreground_turn=turn)["job_id"]
    try:
        jobs.stop(stopped, foreground_turn=turn)
        assert jobs.detach(stopped)["attachment"] == "foreground"
        assert settled(jobs, stopped)["state"] == "cancelled"
    finally:
        jobs.stop(stopped)
    bounded = jobs.start(command, foreground_turn=turn, timeout_seconds=1)["job_id"]
    assert jobs.detach(bounded)["attachment"] == "detached"
    assert settled(jobs, bounded)["state"] == "timed_out"


@pytest.mark.parametrize("pipefail", [False, True])
def test_foreground_resume_rechecks_policy_and_keeps_stopped_and_started_jobs(tmp_path, monkeypatch, pipefail):
    from wairu.sessions.local_process import shell_command_argv
    from wairu.sessions.process_jobs import START_GRACE
    from wairu.sessions.shell_grants import ShellGrantExpired

    launched = []
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned")
    monkeypatch.setattr(jobs, "_launch_supervisor", lambda job_id, **_: launched.append(job_id))
    turn = "a" * 32
    command = "printf hello"
    argv = shell_command_argv(command, pipefail=pipefail)
    first = jobs.start(argv, foreground_turn=turn)["job_id"]
    with jobs.journal.transaction(write=True) as db:
        db.execute("UPDATE local_jobs SET launch_retry_at=launch_retry_at-? WHERE id=?", (2 * START_GRACE, first))
    with pytest.raises(JobError, match="approved command"):
        jobs.resume_foreground(first, turn, "printf different", allow_launch=True, pipefail=pipefail)
    with pytest.raises(JobError, match="Current shell policy"):
        jobs.resume_foreground(first, turn, command, allow_launch=False, pipefail=pipefail)
    with pytest.raises(JobError, match="differs from the queued command's shell"):
        jobs.resume_foreground(first, turn, command, allow_launch=True, pipefail=not pipefail)

    def expired(_db):
        raise ShellGrantExpired("The original grant expired")

    with pytest.raises(ShellGrantExpired):
        jobs.resume_foreground(first, turn, command, allow_launch=True, pipefail=pipefail, before_launch=expired)
    assert jobs.stop(first, foreground_turn=turn)["state"] == "cancelled"
    assert jobs.resume_foreground(first, turn, command, allow_launch=True, pipefail=pipefail) is pipefail

    second = jobs.start(argv, foreground_turn=turn)["job_id"]
    assert jobs.begin(second) is not None
    assert jobs.inspect(second)["state"] == "unknown"
    assert jobs.resume_foreground(
        second, turn, command, allow_launch=True, pipefail=not pipefail, before_launch=expired,
    ) is pipefail
    assert jobs.inspect(second)["state"] == "unknown"
    assert launched == [first, second]


@pytest.fixture
def supervisor_launches(monkeypatch):
    launched = []
    release = Event()

    class PendingSupervisor:
        @staticmethod
        def wait():
            assert release.wait(30)
            return 0

    def spawn(argv, **_):
        launched.append(argv[-1])
        return PendingSupervisor()

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", spawn)
    try:
        yield launched
    finally:
        release.set()


def test_reopening_a_foreground_job_waits_for_its_first_supervisor(tmp_path, supervisor_launches):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned")
    turn = "a" * 32
    command = "printf hello"
    job = jobs.start_shell(command, foreground_turn=turn, defer_supervisor=True)["job_id"]
    with jobs.journal.transaction(write=True) as db:
        db.execute("UPDATE local_jobs SET created=created-120 WHERE id=?", (job,))
    assert jobs.foreground_needs_launch(job, turn)
    assert not supervisor_launches
    jobs.resume_foreground(job, turn, command, allow_launch=True)
    jobs.resume_foreground(job, turn, command, allow_launch=True)
    assert supervisor_launches == [job]
    assert not jobs.foreground_needs_launch(job, turn)


def test_supervisor_startup_window_begins_at_dispatch_even_before_launcher_acknowledges(tmp_path, monkeypatch):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned", startup_timeout_seconds=10)
    turn, command = "a" * 32, "printf 'once\\n' >> runs"
    job = jobs.start_shell(command, foreground_turn=turn, defer_supervisor=True)["job_id"]
    launch = jobs._launch_supervisor
    spawn = subprocess.Popen

    def delayed_dispatch(job_id, *, env=None, foreground_launch_at=None):
        old_request = foreground_launch_at - 60
        with jobs.journal.transaction(write=True) as db:
            db.execute("UPDATE local_jobs SET launch_retry_at=? WHERE id=?", (old_request, job_id))
        launch(job_id, env=env, foreground_launch_at=old_request)

    def wait_before_acknowledging(argv, **options):
        worker = spawn(argv, **options)
        assert worker.wait(timeout=15) == 0
        assert (tmp_path / "runs").read_text() == "once\n"
        return worker

    monkeypatch.setattr(jobs, "_launch_supervisor", delayed_dispatch)
    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", wait_before_acknowledging)
    jobs.resume_foreground(job, turn, command, allow_launch=True)
    state = settled(jobs, job)
    assert state["state"] == "exited" and state["returncode"] == 0
    with jobs.journal.transaction() as db:
        requested, dispatched, started = db.execute(
            "SELECT launch_retry_at, launch_confirmed_at, started FROM local_jobs WHERE id=?", (job,),
        ).fetchone()
    assert 60 <= dispatched - requested and 0 <= started - dispatched < 10
    assert state["supervisor_dispatch_ms"] >= 60_000
    assert 0 <= state["supervisor_claim_ms"] < 10_000


@pytest.mark.parametrize("worker_arrives", [True, False])
def test_supervisor_startup_timeout_survives_a_new_profile(tmp_path, supervisor_launches, worker_arrives):
    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owned", startup_timeout_seconds=120)
    turn, command = "a" * 32, "printf hello"
    job = jobs.start_shell(command, foreground_turn=turn, defer_supervisor=True)["job_id"]
    jobs.resume_foreground(job, turn, command, allow_launch=True)
    with jobs.journal.transaction(write=True) as db:
        db.execute(
            "UPDATE local_jobs SET launch_retry_at=launch_retry_at-30,launch_confirmed_at=launch_confirmed_at-30 WHERE id=?",
            (job,),
        )
    reopened = ProcessJobs(journal, tmp_path, "owned", startup_timeout_seconds=1)
    row = reopened.inspect(job)
    assert row["state"] == "queued" and row["supervisor_start_deadline"] > time.time()
    assert reopened.start_shell(command, job_id=job, foreground_turn=turn, defer_supervisor=True)["job_id"] == job
    assert reopened.inspect(job)["supervisor_start_deadline"] == row["supervisor_start_deadline"]
    reopened.resume_foreground(job, turn, command, allow_launch=True)
    assert supervisor_launches == [job]

    if worker_arrives:
        worker = ProcessJobs.for_worker(jobs.journal.path.parent)
        with worker.worker_lease(job):
            assert worker.begin(job) is not None
            assert reopened.inspect(job)["state"] == "running"
        return

    with jobs.journal.transaction(write=True) as db:
        db.execute(
            "UPDATE local_jobs SET launch_retry_at=launch_retry_at-120,launch_confirmed_at=launch_confirmed_at-120 WHERE id=?",
            (job,),
        )
        [expired_launch] = db.execute("SELECT launch_retry_at FROM local_jobs WHERE id=?", (job,)).fetchone()
    worker = ProcessJobs.for_worker(jobs.journal.path.parent)
    with worker.worker_lease(job):
        assert worker.begin(job, foreground_launch_at=expired_launch) is None
    expired = reopened.inspect(job)
    assert expired["state"] == "unknown" and "supervisor_exit_code" not in expired
    assert expired["startup_retries_remaining"] == 1
    reopened.resume_foreground(job, turn, command, allow_launch=True, automatic=True)
    reopened.resume_foreground(job, turn, command, allow_launch=True, automatic=True)
    assert supervisor_launches == [job, job]
    retry = reopened.inspect(job)
    assert retry["state"] == "queued" and retry["startup_retries_used"] == 1
    assert worker.foreground_start_wait(job, expired_launch) is None
    with worker.worker_lease(job):
        assert worker.begin(job, foreground_launch_at=expired_launch) is None
    assert reopened.inspect(job)["state"] == "queued"


def test_foreground_recovery_observes_early_supervisor_exit_and_reuses_the_approved_job(tmp_path, monkeypatch):
    from wairu.sessions.foreground_jobs import format_foreground_job
    from wairu.sessions.shell_grants import ShellGrantExpired, remember_shell_grant, require_current_shell_grant, revoke_shell_grant

    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owned", startup_timeout_seconds=120)
    turn, command = "a" * 32, "printf 'once\\n' >> runs"
    job = jobs.start_shell(command, foreground_turn=turn, defer_supervisor=True)["job_id"]
    spawn = subprocess.Popen
    launches = []

    def exit_first_supervisor(argv, **kwargs):
        if "wairu.sessions.job_worker" in argv:
            launches.append(argv)
            if len(launches) == 1:
                return spawn([PYTHON, "-B", "-c", "raise SystemExit(23)"], **kwargs)
        return spawn(argv, **kwargs)

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", exit_first_supervisor)
    jobs.resume_foreground(job, turn, command, allow_launch=True)
    reopened = ProcessJobs(journal, tmp_path, "owned")
    observation = until(lambda: view if (view := reopened.observe_foreground(job, turn)).get("supervisor_exit_code") == 23 else None)
    assert observation["job_state"] == "unknown" and "returncode" not in observation
    assert "supervisor exit 23 before command start" in format_foreground_job(job, observation)
    assert not (tmp_path / "runs").exists()
    assert reopened.foreground_needs_launch(job, turn)
    with pytest.raises(JobError, match="Current shell policy blocks"):
        reopened.resume_foreground(job, turn, command, allow_launch=False)

    grant = remember_shell_grant(journal, str(tmp_path), "owned", command, "c" * 64)

    def check_grant(db):
        require_current_shell_grant(db, str(tmp_path), "owned", grant)

    revoke_shell_grant(journal, str(tmp_path), "owned", grant["id"])
    with pytest.raises(ShellGrantExpired, match="revoked"):
        reopened.resume_foreground(job, turn, command, allow_launch=True, before_launch=check_grant)
    grant = remember_shell_grant(journal, str(tmp_path), "owned", command, "c" * 64)
    reopened.resume_foreground(job, turn, command, allow_launch=True, before_launch=check_grant)
    reopened.resume_foreground(job, turn, command, allow_launch=True)
    row = settled(reopened, job)
    assert row["state"] == "exited" and row["returncode"] == 0 and "supervisor_exit_code" not in row
    assert len(launches) == 2
    assert launches[0][-1] == launches[1][-1] == job and launches[0][-2] != launches[1][-2]
    assert (tmp_path / "runs").read_text() == "once\n"


@pytest.mark.parametrize("retries", [0, 1])
async def test_automatic_foreground_startup_retry_keeps_the_recorded_limit_across_resume(tmp_path, monkeypatch, retries):
    from wairu.sessions.foreground_jobs import ForegroundCommand

    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owned", foreground_start_retries=retries)
    turn, job, command = "a" * 32, "b" * 32, "printf 'once\\n' >> runs"
    runner = ForegroundCommand(jobs, job, turn, 4096, env=None, defer_supervisor=True)
    await runner.launch(command, 10)
    spawn = subprocess.Popen
    launches = []

    def exit_supervisors_before_start(argv, **kwargs):
        if "wairu.sessions.job_worker" in argv:
            launches.append(argv)
            if len(launches) <= retries + 1:
                return spawn([PYTHON, "-B", "-c", "raise SystemExit(23)"], **kwargs)
        return spawn(argv, **kwargs)

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", exit_supervisors_before_start)
    await runner.recover(command, allow_launch=True)
    with pytest.raises(JobError, match="before the foreground command started"):
        await asyncio.wait_for(runner.collect(), 15)
    assert len(launches) == retries + 1 and not (tmp_path / "runs").exists()
    assert runner.inspect().get("startup_retries_used", 0) == retries

    reopened = ProcessJobs(journal, tmp_path, "owned", foreground_start_retries=12)
    replacement = ForegroundCommand(reopened, job, turn, 4096, env=None, defer_supervisor=True)
    assert replacement.inspect()["startup_retries_remaining"] == 0
    await replacement.recover(command, allow_launch=True)
    result = await asyncio.wait_for(replacement.collect(), 15)
    assert result["returncode"] == 0 and result["job_id"] == job
    assert replacement.inspect().get("startup_retries_used", 0) == retries
    assert (tmp_path / "runs").read_text() == "once\n"


async def test_automatic_foreground_startup_retry_rechecks_a_revoked_shell_grant(tmp_path, monkeypatch):
    from wairu.sessions.foreground_jobs import ForegroundCommand
    from wairu.sessions.shell_grants import ShellGrantExpired, remember_shell_grant, require_current_shell_grant, revoke_shell_grant

    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owned")
    turn, job, command = "a" * 32, "b" * 32, "printf 'once\\n' >> runs"
    runner = ForegroundCommand(jobs, job, turn, 4096, env=None, defer_supervisor=True)
    grant = remember_shell_grant(journal, str(tmp_path), "owned", command, "c" * 64)
    await runner.launch(command, 10)
    spawn = subprocess.Popen
    launches = []

    def exit_supervisor_before_start(argv, **kwargs):
        if "wairu.sessions.job_worker" in argv:
            launches.append(argv)
            return spawn([PYTHON, "-B", "-c", "raise SystemExit(23)"], **kwargs)
        return spawn(argv, **kwargs)

    def check_grant(db):
        require_current_shell_grant(db, str(tmp_path), "owned", grant)

    async def revoke():
        await asyncio.to_thread(revoke_shell_grant, journal, str(tmp_path), "owned", grant["id"])

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", exit_supervisor_before_start)
    await runner.recover(command, allow_launch=True, before_launch=check_grant)
    with pytest.raises(ShellGrantExpired, match="revoked"):
        await asyncio.wait_for(runner.collect(before_start_retry=revoke), 15)
    assert len(launches) == 1 and not (tmp_path / "runs").exists()
    assert runner.inspect()["startup_retries_remaining"] == 1


@pytest.mark.parametrize("hard_timeout", [1, 3])
def test_foreground_deadline_preserves_original_hard_timeout(tmp_path, hard_timeout):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned")
    job = jobs.start([PYTHON, "-c", "import time; time.sleep(60)"], foreground_turn="a" * 32,
                     timeout_seconds=hard_timeout, detach_after_seconds=1)["job_id"]
    try:
        row = settled(jobs, job)
        assert row["state"] == "timed_out"
        if hard_timeout == 1:
            assert row["attachment"] == "foreground" and "detach_reason" not in row
        else:
            assert row["attachment"] == "detached" and row["detach_reason"] == "foreground_deadline"
    finally:
        jobs.stop(job)


@pytest.mark.parametrize("expired", [False, True])
def test_supervised_verifier_observes_the_absolute_turn_deadline(tmp_path, expired):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned")
    turn = "a" * 32
    deadline = time.time() + (-1 if expired else 5)
    source = "from pathlib import Path; import time; Path('started').touch(); time.sleep(60)"
    command = shlex.join([PYTHON, "-B", "-c", source])
    job = jobs.start_shell(command, foreground_turn=turn, timeout_seconds=30, defer_supervisor=True,
                           require_attachment=True, absolute_deadline=deadline)["job_id"]
    try:
        jobs.resume_foreground(job, turn, command, allow_launch=True)
        row = settled(jobs, job)
        assert (row["state"], row["attachment"], row["absolute_deadline"]) == ("timed_out", "foreground", deadline)
        assert (tmp_path / "started").exists() == (not expired)
        assert "recorded turn deadline" in row["detail"]
    finally:
        jobs.stop(job)


def test_exit_before_foreground_deadline_keeps_shell_result(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owned")
    job = jobs.start([PYTHON, "-c", "print('done'); raise SystemExit(4)"], foreground_turn="a" * 32,
                     timeout_seconds=10, detach_after_seconds=2)["job_id"]
    row = settled(jobs, job)
    assert row["state"] == "exited" and row["returncode"] == 4 and row["attachment"] == "foreground"
    assert jobs.read(job, "stdout", 0, 1024)[1] == b"done\n"


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
def test_owner_avui_takes_over_a_model_terminal_and_returns_to_chat(plan_host):
    avui = pytest.importorskip("avui")
    if not hasattr(avui.Application, "suspend_for"):
        pytest.skip("requires AVUI terminal handoff")
    from tests.unit.test_avui_app import run_terminal_case

    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + "\n[wairu.plugins.jobs]\nenabled=true\n")
    code = (
        "print('PTY shell ready',flush=True)\n"
        "assert input() == 'first'\n"
        "print('\\x1b[?1049h\\x1b[?25l' + 'First input delivered',flush=True)\n"
        "assert input() == 'second'\n"
        "print('Second input delivered',flush=True); raise SystemExit(6)\n"
    )
    delivered = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "AVUI terminal takeover fixture"
        if transport.native_feedback(messages, "open-pty"):
            if not delivered:
                delivered.append(json.loads(transport.native_feedback(messages, "open-pty")[1][1]))
            if any(row["role"] == "user" and row["content"] == "Chat after terminal." for row in messages):
                return "The same conversation is still open."
            return "The interactive job is ready."
        return "open-pty", "start_terminal", {"argv": [PYTHON, "-c", code], "label": "Interactive fixture"}

    model.answer = answer
    jobs = ProcessJobs(SessionJournal(workspace / ".local/share/wairu/journal"), workspace)

    def attach():
        [job] = delivered
        return f"/jobs attach {job['job_id']}\r".encode()

    def reattach():
        [job] = delivered
        row = jobs.inspect(job["job_id"])
        assert row["state"] == "running"
        return f"/jobs attach {job['job_id']} {row['stdout_bytes']}\r".encode()

    try:
        run_terminal_case(
            [*command, "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns"],
            {**env, "TERM": "xterm-256color", "LC_ALL": "C"},
            [
                (b"Enter sends", b"Open the terminal.\r"),
                (b"/allow 1", b"/allow 1\r"),
                ("The interactive job is ready.", attach),
                (b"PTY shell ready", b"first\r"),
                (b"First input delivered", b"\x1d"),
                ("Terminal detached · Returned to chat", reattach),
                (b"disconnects from this job", b"second\r"),
                ("Terminal ended · Returned to chat", b"Chat after terminal.\r"),
                ("The same conversation is still open.", b"/quit\r"),
            ],
            cwd=workspace, dimensions=(27, 110), line_input=False,
        )
        [job] = delivered
        row = settled(jobs, job["job_id"])
        assert row["returncode"] == 6
        assert jobs.read(row["id"], "stdout", 0, 4096)[1].count(b"input delivered") == 2
    finally:
        for row in jobs.list():
            jobs.stop(row["id"])
            settled(jobs, row["id"])


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("automatic", [False, True], ids=["manual", "deadline"])
def test_owner_avui_detaches_running_shell(plan_host, automatic):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_links import inspect_effect_link

    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + PROFILE + ("detach_after_seconds=2\n" if automatic else ""))
    code = (
        "from pathlib import Path\nimport time\n"
        "Path('invocations').open('a').write('run\\n'); print('before',flush=True)\n"
        "while not Path('finish').exists(): time.sleep(.025)\n"
        "print('after',flush=True)"
    )
    shell = f"{shlex.quote(PYTHON)} -c {shlex.quote(code)}"
    delivered = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "AVUI detach fixture"
        if exchange := transport.native_feedback(messages, "shell"):
            delivered.append(json.loads(exchange[1][1]))
            return "You can keep chatting."
        return "shell", "run_command", {"command": shell, "timeout": 45}

    def release():
        [row] = jobs.list()
        assert row["state"] == "running" and row["attachment"] == "detached"
        (workspace / "finish").touch()
        return b""

    def detach():
        until((workspace / "invocations").exists)
        return b"/detach\r"

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace)
    traces = workspace / "traces"
    traces.mkdir()
    model.answer = answer
    env = {**env, "TERM": "xterm-256color", "LC_ALL": "C"}
    try:
        run_terminal_case(
            [*command, "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns", "--trace-dir", str(traces)],
            env, [
                (b"Enter sends", b"Run the shell command\r"),
                (b"/allow 1", b"/allow 1\r"),
                *([(b"/detach to keep", detach)] if not automatic else []),
                (b"continues in the background", b""),
                (b"You can keep chatting.", release),
                (b"Job exited", b"/quit\r"),
            ],
            cwd=workspace, dimensions=(27, 110), line_input=False,
        )
    finally:
        (workspace / "finish").touch()
    [job] = delivered
    assert (workspace / "invocations").read_text() == "run\n"
    assert jobs.read(job["job_id"], "stdout", 0, 4096)[1] == b"before\nafter\n"
    [capture] = traces.glob("*.jsonl")
    report = inspect_trace(capture)
    [link] = [item for item in report["effect_links"] if item["kind"] == "effect.succeeded"]
    detail = inspect_effect_link(journal, str(workspace), report["turn_id"], link)
    assert detail["disposition"] == "Shell detached" and detail["job_id"] == job["job_id"]
    assert detail.get("detach_reason") == ("foreground_deadline" if automatic else None)
    assert "exit_code" not in detail


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("automatic", [False, True], ids=["manual", "deadline"])
def test_headless_cli_reports_detach_without_a_successful_exit(plan_host, automatic):
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + PROFILE + ("detach_after_seconds=2\n" if automatic else ""))
    code = (
        "from pathlib import Path\nimport time\nPath('invocations').open('a').write('run\\n')\n"
        "while not Path('finish').exists(): time.sleep(.025)\n"
        "print('real exit'); raise SystemExit(4)"
    )
    shell = f"{shlex.quote(PYTHON)} -c {shlex.quote(code)}"

    def answer(body):
        if exchange := transport.native_feedback(body["messages"], "shell"):
            assert json.loads(exchange[1][1])["returncode"] is None
            return "The command continues as a background job."
        return "shell", "run_command", {"command": shell, "timeout": 90}

    model.answer = answer
    jobs = ProcessJobs(SessionJournal(workspace / ".local/share/wairu/journal"), workspace)
    args = [*command, "-p", "Run the build.", "--engine", "lite", "--record-turn", "--output-format", "jsonl",
            "--allowed-tools", "run_command"]
    with subprocess.Popen(args, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as run:
        try:
            def command_started():
                if run.poll() is not None:
                    _, stderr = run.communicate()
                    pytest.fail(f"Headless Wairu exited before starting the command. {stderr}")
                return (workspace / "invocations").exists()

            until(command_started, seconds=50)
            [row] = jobs.list()
            job = row["id"]
            if not automatic:
                moved = subprocess.run([*command, "jobs", "detach", job], cwd=workspace, env=env,
                                       text=True, capture_output=True, timeout=25, check=True)
                assert json.loads(moved.stdout)["attachment"] == "detached"
            stdout, stderr = run.communicate(timeout=35)
            assert run.returncode == 0, stderr
            frames = [json.loads(line) for line in stdout.splitlines()]
            [outcome] = [item for item in frames if item["type"] == "tool.settled"]
            assert outcome["ok"] is False and outcome["state"] == "detached" and outcome["job_id"] == job
            assert outcome.get("detach_reason") == ("foreground_deadline" if automatic else None)
            assert frames[-1]["result"]["response"] == "The command continues as a background job."
            assert jobs.inspect(job)["state"] == "running"
        finally:
            (workspace / "finish").touch()
            if run.poll() is None:
                run.kill()
                run.wait()
    assert settled(jobs, job)["returncode"] == 4
    assert (workspace / "invocations").read_text() == "run\n"
