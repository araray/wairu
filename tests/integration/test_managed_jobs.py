"""Qualify the packaged Wairu commands against an opt-in local Docker engine."""

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    _turn,
    acp,
)
from tests.integration.test_process_jobs import until
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.managed_jobs import ManagedJobError, ManagedJobScope
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link

IMAGE = os.environ.get("WAIRU_MANAGED_DOCKER_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="set WAIRU_MANAGED_DOCKER_IMAGE to a local Python image")

_CUT = """
import asyncio
from pathlib import Path
from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
from wairu.cli.main import main
start = DockerManagedExecution.start_process
async def pause(self, request):
    handle = await start(self, request)
    Path('docker-admitted').write_text(handle.generation)
    await asyncio.Event().wait()
DockerManagedExecution.start_process = pause
main()
"""

_NATIVE_CUT = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    if wire_id == 'docker-open' and kind == os.environ['WAIRU_MANAGED_NATIVE_CUT']:
        if kind == 'effect.started':
            await original(self, kind, step, wire_id, **body)
        else:
            assert body['result']['success']
        Path('native-docker-cut').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""

def test_managed_cli_adopts_reads_and_cancels_in_original_docker_target(tmp_path):
    pytest.importorskip("docker")
    workspace, other, home = (tmp_path / name for name in ("workspace", "other", "home"))
    for folder in (workspace, other, home):
        folder.mkdir()
    (workspace / "host-only-marker").touch()
    config = tmp_path / "wairu.toml"
    config.write_text(
        "[wairu.managed_execution]\nenabled=true\n"
        f"image={json.dumps(IMAGE)}\nworkspace_root=\"/tmp\"\n",
    )
    command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config), "jobs", "managed"]
    env = {**os.environ, "HOME": str(home), "WAIRU_DOCKER_FIXTURE_HOST_ENV": "host-only"}

    def cli(*args, cwd=workspace, check=True):
        proc = subprocess.run([*command, *args], cwd=cwd, env=env, text=True, capture_output=True, timeout=20)
        if not check:
            return proc
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    proof = (
        "import os; assert os.getuid()==65534 and os.getcwd()=='/tmp'; "
        "assert not os.path.exists('host-only-marker') and 'WAIRU_DOCKER_FIXTURE_HOST_ENV' not in os.environ; "
        "os.write(1,b'\\xff\\0'+b'abcd'); os.write(2,b'diagnostic'); raise SystemExit(7)"
    )
    args = ("start", "probe", "--output-limit", "4", "--", "python3", "-c", proof)
    capabilities = cli("environment")
    assert capabilities["network"] == "disabled" and capabilities["separate_streams"] and not capabilities["pty"]

    admitted = []
    try:
        with subprocess.Popen(
            [sys.executable, "-c", _CUT, *command[1:], *args],
            cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as process:
            try:
                marker = workspace / "docker-admitted"
                until(marker.exists)
                admitted.append("probe")
            finally:
                process.kill()
                process.wait(timeout=5)
        first = cli("show", "probe")["handle"]
        assert first["generation"] == marker.read_text()
        assert cli(*args)["handle"] == first
        assert cli("show", "probe", cwd=other, check=False).returncode == 1
        assert "different request" in cli("start", "probe", "--", "true", check=False).stderr
        settled = cli("wait", "probe")
        assert settled["handle"] == first and (settled["state"], settled["returncode"]) == ("exited", 7)
        page = cli("read", "probe", "--limit", "2", "--base64")
        tail = cli("read", "probe", "--offset", str(page["next_offset"]), "--base64")
        assert base64.b64decode(page["base64"]) == b"\xff\0" and base64.b64decode(tail["base64"]) == b"ab"
        assert not page["eof"] and tail["eof"] and tail["dropped_bytes"] == 2
        diagnostic = cli("read", "probe", "--stream", "stderr")
        assert diagnostic["text"] == "diag" and diagnostic["dropped_bytes"] == 6

        launch = (
            "import subprocess,sys,time; "
            "subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
            "print('ready',flush=True); time.sleep(60)"
        )
        cli("start", "cancel", "--", "python3", "-c", launch)
        admitted.append("cancel")
        until(lambda: cli("read", "cancel")["text"] == "ready\n")
        assert cli("stop", "cancel")["cancellation"] == "accepted"
        assert cli("wait", "cancel")["state"] == "cancelled"

        cli("start", "deadline", "--timeout", "1", "--", "python3", "-c", launch)
        admitted.append("deadline")
        assert cli("wait", "deadline")["state"] == "timed_out"
    finally:
        for key in admitted:
            if cli("show", key)["state"] == "running":
                cli("stop", key)
                cli("wait", key)
            cli("remove", key)

    assert cli("show", "probe", check=False).returncode == 1


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("cut", ["effect.started", "tool.result"])
async def test_native_docker_approval_recovery_and_control(plan_host, cut):
    pytest.importorskip("docker")
    workspace, _, model, transport, command, env = plan_host
    config = Path(command[-1])
    original = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, original + (
        "\n[wairu.managed_execution]\nenabled=true\n"
        f"image={json.dumps(IMAGE)}\nworkspace_root=\"/tmp\"\n"
    ))
    argv = ["python3", "-c", "import os,time; print(os.getcwd(),flush=True); time.sleep(90)"]
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Managed Docker fixture"
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert {"start_managed_job", "read_managed_job", "stop_managed_job", "wait_managed_job"} <= names

        def result(wire):
            if exchange := transport.native_feedback(messages, wire):
                assert len(exchange) == 2
                return json.loads(exchange[1][1])
            return None

        if settled := result("docker-wait"):
            assert settled["state"] == "cancelled"
            return "The managed job was cancelled."
        if not (job := result("docker-open")):
            return "docker-open", "start_managed_job", {"argv": argv, "timeout_seconds": 90}
        identity = {field: job[field] for field in ("operation_key", "generation")}
        returned[:] = [job]
        if stopped := result("docker-stop"):
            assert stopped["cancellation"] == "accepted"
            return "docker-wait", "wait_managed_job", {**identity, "wait_seconds": 5}
        if output := result("docker-read"):
            assert output["text"] == "/tmp\n"
            return "docker-stop", "stop_managed_job", identity
        return "docker-read", "read_managed_job", identity

    model.answer = answer
    owner = EditorClient(workspace)
    path = workspace / "native-docker-cut"
    async with acp.spawn_agent_process(
        owner, sys.executable, "-c", _NATIVE_CUT, *command[1:], "acp", cwd=workspace,
        env={**env, "WAIRU_MANAGED_NATIVE_CUT": cut}, use_unstable_protocol=True,
    ) as (connection, process):
        session = await _new(connection, workspace)
        prompt = asyncio.create_task(_prompt(connection, session, "Run an isolated Docker job."))
        try:
            await asyncio.to_thread(until, path.exists)
            process.kill()
            await process.wait()
        finally:
            prompt.cancel()
            await asyncio.gather(prompt, return_exceptions=True)

    [review] = owner.permissions
    view = json.loads(review.content[0].content.text)
    assert review.title == "start_managed_job" and view["argv"] == argv
    assert view["target"]["image_id"].startswith("sha256:") and view["target"]["workspace_root"] == "/tmp"
    key = view["operation_key"]
    scope = ManagedJobScope({"image": IMAGE}, str(workspace), session)
    traces = workspace / "managed-traces"
    traces.mkdir()
    editor = EditorClient(workspace)
    try:
        async with scope.backend() as backend:
            before = await backend.lookup_operation(key)
        assert (before is not None) is (cut == "tool.result")
        async with acp.spawn_agent_process(
            editor, *command, "acp", "--trace-dir", str(traces), cwd=workspace, env=env, use_unstable_protocol=True,
        ) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            count = len(model.requests)
            assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
        if cut == "effect.started":
            assert len(model.requests) == count and not editor.permissions and not returned
            assert "Unconfirmed start_managed_job" in _messages(editor, "agent_message_chunk")
            async with scope.backend() as backend:
                assert await backend.lookup_operation(key) is None
        else:
            [job] = returned
            assert job["owner"] == session and job["generation"] == before.handle.generation
            assert [permission.title for permission in editor.permissions] == ["stop_managed_job"]
            assert any(
                (getattr(update, "field_meta", None) or {}).get("wairu.dev/managedJob", {}).get("operation_key") == key
                for _, update in editor.updates
            )
            turn = _turn(workspace, session)
            [capture] = traces.glob("*.jsonl")
            trace = await asyncio.to_thread(inspect_trace, capture)
            [link] = [link for link in trace["effect_links"] if link["kind"] == "effect.reconciled"]
            journal = SessionJournal(workspace / ".local/share/wairu/journal")
            detail = await asyncio.to_thread(inspect_effect_link, journal, str(workspace), turn.id, link)
            assert detail["disposition"] == "Saved Docker admission reused"
            def cli_show(owner):
                return subprocess.run(
                    [*command, "jobs", "managed", "--session", owner, "show", key],
                    cwd=workspace, env=env, capture_output=True, text=True, timeout=20,
                )

            visible = await asyncio.to_thread(cli_show, session)
            visible.check_returncode()
            assert json.loads(visible.stdout)["handle"]["generation"] == job["generation"]
            assert (await asyncio.to_thread(cli_show, "unrelated-session")).returncode == 1
    finally:
        async with scope.backend() as backend:
            if final := await backend.lookup_operation(key):
                if final.state == "running":
                    await backend.cancel_process(final.handle)
                    await backend.wait_process(final.handle, 5)
                await backend.remove_process(final.handle)


async def test_reviewed_docker_job_cannot_launch_at_changed_image_root(tmp_path):
    pytest.importorskip("docker")
    original = ManagedJobScope({"image": IMAGE}, str(tmp_path), "session")
    changed = ManagedJobScope({"image": IMAGE, "workspace_root": "/"}, str(tmp_path), "session")
    args = {"argv": ["python3", "-c", "raise SystemExit(7)"]}
    review = await original.prepare("root-drift", args)
    try:
        with pytest.raises(ManagedJobError, match="changed since approval"):
            await changed.launch("root-drift", args, review)
        async with original.backend() as backend:
            assert await backend.lookup_operation("root-drift") is None
    finally:
        async with changed.backend() as backend:
            if job := await backend.lookup_operation("root-drift"):
                await backend.wait_process(job.handle, 5)
                await backend.remove_process(job.handle)


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
def test_headless_recorded_managed_job_respects_scope_and_approval(plan_host):
    pytest.importorskip("docker")
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + (
        "\n[wairu.managed_execution]\nenabled=true\n" + f"image={json.dumps(IMAGE)}\n"
    ))
    admissions = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Managed headless fixture"
        if evidence := transport.native_feedback(messages, "docker-wait"):
            assert json.loads(evidence[1][1])["returncode"] == 7
            return "The Docker probe exited with status seven."
        if receipt := transport.native_feedback(messages, "docker-open"):
            admitted = json.loads(receipt[1][1])
            admissions.append(admitted)
            identity = {field: admitted[field] for field in ("operation_key", "generation")}
            return "docker-wait", "wait_managed_job", identity
        return "docker-open", "start_managed_job", {"argv": ["python3", "-c", "raise SystemExit(7)"]}

    model.answer = answer
    try:
        result = subprocess.run([
            *command, "-p", "Run the approved Docker probe.", "--engine", "lite", "--record-turn",
            "--allowed-tools", "start_managed_job", "--output-format", "json",
        ], cwd=workspace, env=env, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        [job] = admissions
        assert job["owner"] == report["session_id"] == f"headless-{report['turn_id']}"
        assert "exited with status seven" in report["response"]
    finally:
        async def cleanup():
            for job in admissions:
                scope = ManagedJobScope({"image": IMAGE}, str(workspace), job["owner"])
                async with scope.backend() as backend:
                    if status := await backend.lookup_operation(job["operation_key"]):
                        if status.state == "running":
                            await backend.wait_process(status.handle, 5)
                        await backend.remove_process(status.handle)

        asyncio.run(cleanup())
