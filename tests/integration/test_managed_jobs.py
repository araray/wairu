"""Qualify the packaged Wairu commands against an opt-in local Docker engine."""

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration._managed_ssh_fixture import ssh_endpoint as ssh_endpoint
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
from wairu.git_environment import repository_environment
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
if legacy := os.environ.get('WAIRU_MANAGED_LEGACY_CATALOG'):
    from dataclasses import replace
    from wairu.plugins.builtin.managed_jobs import (
        ManagedJobsPlugin, PRE_ARTIFACT_START_DESCRIPTION, PRE_WORKSPACE_START_DESCRIPTION,
    )
    original_tools = ManagedJobsPlugin.get_tools
    excluded = {'read_managed_artifact', 'list_managed_artifacts'}
    removed = {'artifacts'}
    description = PRE_ARTIFACT_START_DESCRIPTION
    if legacy == 'image':
        excluded.add('read_managed_source')
        removed.add('git_ref')
        description = PRE_WORKSPACE_START_DESCRIPTION
    def legacy_catalog(self):
        return [
            replace(tool, description=description, parameters={k: v for k, v in tool.parameters.items() if k not in removed})
            if tool.name == 'start_managed_job' else tool
            for tool in original_tools(self) if tool.name not in excluded
        ]
    ManagedJobsPlugin.get_tools = legacy_catalog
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


def _git_fixture(workspace, content, *, initialize=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(workspace), *args], env=repository_environment(), timeout=10)

    if initialize:
        git("init", "-q")
        (workspace / ".gitattributes").write_text("committed.txt export-ignore\n")
    (workspace / "committed.txt").write_bytes(content)
    git("add", "--", "committed.txt", ".gitattributes")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Snapshot")
    return git("rev-parse", "HEAD").decode("ascii").strip()


def _ssh_profile(settings):
    return "\n[wairu.managed_execution.ssh]\n" + "".join(
        f"{key}={json.dumps(value)}\n" for key, value in settings.items()
    )


def test_ssh_docker_cli_reconnects_to_exact_job_after_client_loss(tmp_path, ssh_endpoint):
    pytest.importorskip("docker")
    target, wrong_keys = ssh_endpoint
    config = tmp_path / "wairu.toml"
    local = tmp_path / "local.toml"
    base = "[wairu.managed_execution]\nenabled=true\n" + f"image={json.dumps(IMAGE)}\n"
    local.write_text(base)
    config.write_text(base + _ssh_profile(target))
    executable = str(Path(sys.executable).with_name("wairu"))
    env = {**os.environ, "HOME": str(tmp_path)}

    def command(profile):
        return [executable, "--config", str(profile), "jobs", "managed"]

    def cli(*args, profile=config, fail=False):
        child = subprocess.run([*command(profile), *args], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=20)
        assert child.returncode == (1 if fail else 0), child.stderr
        return child.stderr if fail else json.loads(child.stdout)

    code = (
        "import os,pathlib; print('SSH generation', flush=True); "
        "(pathlib.Path(os.environ['LLMCORE_ARTIFACT_DIR'])/'result').write_bytes(b'\\xff\\x00via SSH')"
    )
    args = ("start", "echo", "--artifact", "result", "--", "python3", "-c", code)
    tap = """
from contextlib import asynccontextmanager
from pathlib import Path
from llmcore.agents.sandbox import managed_ssh
original = managed_ssh.forward_docker_socket
@asynccontextmanager
async def under_observation(config):
    async with original(config) as result:
        Path('forwarding-socket').write_text(result[0])
        yield result
managed_ssh.forward_docker_socket = under_observation
"""
    local_job = cli("start", "echo", "--", "python3", "-c", "print('local generation')", profile=local)
    admitted = False
    try:
        wrong = tmp_path / "wrong.toml"
        wrong.write_text(base + _ssh_profile({**target, "known_hosts": wrong_keys}))
        assert "host key verification failed" in cli(*args, profile=wrong, fail=True)
        unavailable = tmp_path / "missing.toml"
        unavailable.write_text(base + _ssh_profile({**target, "socket_path": target["socket_path"] + ".missing"}))
        assert "Docker socket on the managed SSH target" in cli(*args, profile=unavailable, fail=True)
        current = cli("environment")
        assert current["id"] != cli("environment", profile=local)["id"]
        assert current["ssh"] == {
            key: target[key] for key in ("host", "port", "user", "socket_path")
        } | {"known_hosts_sha256": hashlib.sha256(Path(target["known_hosts"]).read_bytes()).hexdigest()}
        assert cli("list")["operations"] == []
        mark = tmp_path / "docker-admitted"
        with subprocess.Popen(
            [sys.executable, "-c", tap + _CUT, *command(config)[1:], *args],
            cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as child:
            try:
                until(mark.exists)
                admitted = True
                original = Path((tmp_path / "forwarding-socket").read_text())
                assert original.is_socket() and original.parent.stat().st_mode & 0o777 == 0o700
            finally:
                child.kill()
                child.wait(timeout=5)
        until(lambda: not original.parent.exists())
        handle = cli("show", "echo")["handle"]
        assert handle["generation"] == mark.read_text() and handle != local_job["handle"]
        assert cli(*args)["handle"] == handle
        assert cli("wait", "echo")["returncode"] == 0
        assert cli("read", "echo")["text"] == "SSH generation\n"
        assert cli("read", "echo", profile=local)["text"] == "local generation\n"
        pin = ("--generation", handle["generation"])
        [receipt] = cli("artifacts", "echo", *pin)["artifacts"]
        cli("export", "echo", "result", "copy.bin", *pin, "--sha256", receipt["sha256"])
        assert (tmp_path / "copy.bin").read_bytes() == b"\xff\x00via SSH"
    finally:
        if admitted:
            cli("wait", "echo")
            cli("remove", "echo")
        cli("wait", "echo", profile=local)
        cli("remove", "echo", profile=local)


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

        payload = b"\xff\0committed"
        revision = _git_fixture(workspace, payload, initialize=True)
        page = cli("source", "HEAD", "committed.txt", "--base64")
        assert page["revision"] == revision and base64.b64decode(page["base64"]) == payload
        (workspace / "committed.txt").write_bytes(b"dirty")
        started = cli("start", "staged", "--git-ref", revision, "--", "python3", "-c",
                      "import os; os.write(1, open('committed.txt','rb').read())")
        admitted.append("staged")
        assert started["source"]["revision"] == revision
        assert cli("wait", "staged")["returncode"] == 0
        assert base64.b64decode(cli("read", "staged", "--base64")["base64"]) == payload
    finally:
        for key in admitted:
            if cli("show", key)["state"] == "running":
                cli("stop", key)
                cli("wait", key)
            cli("remove", key)

    assert cli("show", "probe", check=False).returncode == 1


def test_managed_cli_exports_a_settled_generation_without_replacing_files(tmp_path):
    pytest.importorskip("docker")
    config = tmp_path / "wairu.toml"
    config.write_text("[wairu.managed_execution]\nenabled=true\n" + f"image={json.dumps(IMAGE)}\n")
    command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config), "jobs", "managed"]
    env = {**os.environ, "HOME": str(tmp_path)}

    def cli(*args, fail=False):
        proc = subprocess.run([*command, *args], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=20)
        if fail:
            assert proc.returncode == 1, proc.stdout
            return proc.stderr
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    script = """
import os
from pathlib import Path
root = Path(os.environ['LLMCORE_ARTIFACT_DIR'])
(root / 'build').mkdir()
blob = root / 'build' / 'blob'
blob.write_bytes(b'\\xff\\0artifact')
blob.chmod(0o600)
(root / 'build').chmod(0o700)
(root / 'empty').touch()
(root / 'link').symlink_to('/etc/passwd')
(root / 'ancestor').symlink_to('/etc', target_is_directory=True)
(root / 'hardlink').touch()
os.link(root / 'hardlink', root / 'other-hardlink')
with (root / 'large').open('wb') as stream:
    stream.truncate(4 * 1024 * 1024 + 1)
raise SystemExit(7)
"""
    declared = ("build/blob", "empty", "link", "ancestor/passwd", "hardlink", "large", "missing", "build")
    started = cli("start", "artifact", *(item for path in declared for item in ("--artifact", path)), "--", "python3", "-c", script)
    handle = started["handle"]
    pin = ("--generation", handle["generation"])
    try:
        assert cli("wait", "artifact")["returncode"] == 7
        manifest = cli("artifacts", "artifact", *pin)
        assert manifest["handle"] == handle
        assert [row["path"] for row in manifest["artifacts"]] == list(declared)
        assert [row["state"] for row in manifest["artifacts"]] == [
            "ready", "ready", "unsafe_or_changed", "unsafe_or_changed", "unsafe_or_changed", "too_large",
            "missing", "unsafe_or_changed",
        ]
        receipt = manifest["artifacts"][0]
        exact = b"\xff\0artifact"
        assert (receipt["byte_count"], receipt["sha256"]) == (len(exact), hashlib.sha256(exact).hexdigest())
        export = ("export", "artifact", "build/blob", "bundle.bin")
        assert "changed" in cli(*export, "--generation", "0" * 64, fail=True)
        assert "expected digest" in cli(*export, *pin, "--sha256", "0" * 64, fail=True)
        assert "was not declared" in cli("export", "artifact", "other-hardlink", "bundle.bin", *pin, fail=True)
        assert not (tmp_path / "bundle.bin").exists()
        assert cli(*export, *pin, "--sha256", receipt["sha256"])["artifact"] == receipt
        file = tmp_path / "bundle.bin"
        assert file.read_bytes() == exact and file.stat().st_mode & 0o777 == 0o600
        file.write_bytes(b"newer local bytes")
        assert "File exists" in cli(*export, *pin, fail=True)
        assert file.read_bytes() == b"newer local bytes"
        (tmp_path / "alias.bin").symlink_to(file)
        assert "File exists" in cli("export", "artifact", "build/blob", "alias.bin", *pin, fail=True)
        assert file.read_bytes() == b"newer local bytes" and (tmp_path / "alias.bin").is_symlink()
        assert cli("export", "artifact", "empty", "empty.bin", *pin)["artifact"]["byte_count"] == 0
    finally:
        cli("remove", "artifact")

    replacement = cli(
        "start", "artifact", "--artifact", "pending", "--", "python3", "-c",
        "import os,pathlib,time; "
        "(pathlib.Path(os.environ['LLMCORE_ARTIFACT_DIR'])/'pending').write_bytes(b'partial'); time.sleep(60)",
    )
    current = ("--generation", replacement["handle"]["generation"])
    try:
        assert current != pin and "changed" in cli("artifacts", "artifact", *pin, fail=True)
        assert "settle" in cli("artifacts", "artifact", *current, fail=True)
        assert cli("stop", "artifact")["cancellation"] == "accepted"
        assert cli("wait", "artifact")["state"] == "cancelled"
        assert cli("artifacts", "artifact", *current)["artifacts"][0]["state"] == "unavailable"
    finally:
        if cli("show", "artifact")["state"] == "running":
            cli("stop", "artifact")
            cli("wait", "artifact")
        cli("remove", "artifact")


async def test_managed_inventory_pages_by_generation_and_filters_owner_and_profile(tmp_path):
    pytest.importorskip("docker")
    from llmcore.agents.sandbox.managed import ProcessHandle

    profile = tmp_path / "wairu.toml"
    profile.write_text("[wairu.managed_execution]\nenabled=true\n" + f"image={json.dumps(IMAGE)}\n")
    configured = {"image": IMAGE}
    own = ManagedJobScope(configured, str(tmp_path), "owner")
    foreign = ManagedJobScope(configured, str(tmp_path), "foreign")
    old_profile = ManagedJobScope({**configured, "workspace_root": "/"}, str(tmp_path), "owner")
    admitted = []
    arguments = {"argv": ["python3", "-c", "pass"]}

    async def list_jobs(*args, owner="owner", fail=False):
        child = await asyncio.create_subprocess_exec(
            str(Path(sys.executable).with_name("wairu")), "--config", str(profile),
            "jobs", "managed", "--session", owner, "list", *args, cwd=tmp_path,
            env={**os.environ, "HOME": str(tmp_path)}, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(child.communicate(), 20)
        assert child.returncode == (1 if fail else 0), err.decode()
        return err.decode() if fail else json.loads(out)

    try:
        for scope, key in ((own, "older"), (foreign, "another-owner"), (old_profile, "another-profile"), (own, "newer")):
            admitted.append((scope, key, (await scope.start(key, arguments))["handle"]))
        page = await list_jobs("--limit", "1")
        assert [row["handle"]["operation_key"] for row in page["operations"]] == ["newer"]
        assert page["next_before"] == admitted[-1][2]
        after = await list_jobs("--limit", "1", "--before", "newer", page["next_before"]["generation"])
        assert [row["handle"]["operation_key"] for row in after["operations"]] == ["older"]
        assert after["next_before"] is None
        assert "No managed job" in await list_jobs("--before", "newer", page["next_before"]["generation"], owner="foreign", fail=True)
        async with own.backend() as backend:
            with pytest.raises(ValueError, match="different execution target"):
                await backend.list_operations(1, before=ProcessHandle(**admitted[1][2]))
            status = await backend.lookup_operation("newer")
            await backend.wait_process(status.handle, 5)
            await backend.remove_process(status.handle)
            with pytest.raises(ValueError, match="was removed"):
                await backend.list_operations(1, before=status.handle)
    finally:
        for scope, key, _ in admitted:
            async with scope.backend() as backend:
                if status := await backend.lookup_operation(key):
                    await backend.wait_process(status.handle, 5)
                    await backend.remove_process(status.handle)


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("ssh", [False, True], ids=["local", "ssh"])
def test_avui_follows_and_exports_the_original_managed_docker_job(plan_host, ssh, request):
    pytest.importorskip("docker")
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    workspace, _, model, transport, command, env = plan_host
    ssh_target = request.getfixturevalue("ssh_endpoint")[0] if ssh else None
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + "\n[wairu.managed_execution]\nenabled=true\n"
                       + f"image={json.dumps(IMAGE)}\n" + (_ssh_profile(ssh_target) if ssh else ""))
    payload = b"\xff\x00archived\n"
    revision = _git_fixture(workspace, payload, initialize=True)
    output_path = workspace / "saved artifact.bin"
    output_path.write_bytes(b"existing destination")
    saved = workspace / "other artifact.bin"
    started = []
    code = (
        "import os,pathlib; "
        "(pathlib.Path(os.environ['LLMCORE_ARTIFACT_DIR'])/'bundle.bin').write_bytes("
        "pathlib.Path('committed.txt').read_bytes()); print('Docker build diagnostic'); raise SystemExit(7)"
    )

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "AVUI Docker fixture"
        if any(row["role"] == "user" and row["content"] == "Back to chat." for row in messages):
            return "Chat continues after Docker inspection."
        if settled := transport.native_feedback(messages, "docker-exit"):
            assert json.loads(settled[1][1])["returncode"] == 7
            return "The Docker job is settled."
        if result := transport.native_feedback(messages, "docker-avui"):
            job = json.loads(result[1][1])
            started.append(job)
            return "docker-exit", "wait_managed_job", {field: job[field] for field in ("operation_key", "generation")}
        return "docker-avui", "start_managed_job", {
            "argv": ["python3", "-c", code], "git_ref": revision, "artifacts": ["bundle.bin"],
        }

    model.answer = answer
    try:
        app = [*command, "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns", "--session", "docker-dashboard"]
        terminal = {**env, "TERM": "xterm-256color", "LC_ALL": "C"}
        run_terminal_case(
            app, terminal,
            [
                (b"Enter sends", b"Run the Docker fixture.\r"),
                (b"/allow 1", b"/allow 1\r"),
                (b"The Docker job is settled.", b"/quit\r"),
            ], cwd=workspace, dimensions=(29, 115), line_input=False,
        )
        run_terminal_case(
            app, terminal,
            [
                (b"The Docker job is settled.", b"/jobs managed\r"),
                (b"Docker jobs", b"\r"),
                ("SSH · root@127.0.0.1".encode() if ssh else b"Follow stdout", b"\r"),
                (b"Docker build diagnostic", b"\x1b"),
                (b"bundle.bin", b"\x1b[B\x1b[B\r"),
                (b"Enter saves", b"saved artifact.bin\r"),
                (b"File exists", b"\x01other artifact.bin\r"),
                (b"Saved", b"\x1b"),
                (b"Esc returns to chat", b"\x1b"),
                (b"The Docker job is settled.", b"Back to chat.\r"),
                (b"Chat continues after Docker inspection.", b"/quit\r"),
            ], cwd=workspace, dimensions=(29, 115), line_input=False,
        )
        assert saved.read_bytes() == payload and saved.stat().st_mode & 0o777 == 0o600
        assert output_path.read_bytes() == b"existing destination"
    finally:
        async def remove(job):
            scope = ManagedJobScope({"image": IMAGE, **({"ssh": ssh_target} if ssh else {})}, str(workspace), job["owner"])
            async with scope.backend() as backend:
                if status := await backend.lookup_operation(job["operation_key"]):
                    if status.state == "running":
                        await backend.cancel_process(status.handle)
                        await backend.wait_process(status.handle, 5)
                    await backend.remove_process(status.handle)

        for job in started:
            asyncio.run(remove(job))


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize(("cut", "snapshot", "artifact", "ssh"), [
    ("effect.started", False, False, False), ("tool.result", False, False, False),
    ("tool.result", True, False, False), ("tool.result", True, True, False), ("tool.result", True, True, True),
])
async def test_native_docker_approval_recovery_and_control(plan_host, cut, snapshot, artifact, ssh, request):
    pytest.importorskip("docker")
    workspace, _, model, transport, command, env = plan_host
    ssh_target = request.getfixturevalue("ssh_endpoint")[0] if ssh else None
    config = Path(command[-1])
    original = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, original + (
        "\n[wairu.managed_execution]\nenabled=true\n"
        f"image={json.dumps(IMAGE)}\nworkspace_root=\"/tmp\"\n" + (_ssh_profile(ssh_target) if ssh else "")
    ))
    argv = ["python3", "-c", "import os,time; print(os.getcwd(),flush=True); time.sleep(90)"]
    if snapshot:
        revision = await asyncio.to_thread(_git_fixture, workspace, b"approved\n", initialize=True)
        await asyncio.to_thread((workspace / "committed.txt").write_bytes, b"dirty\n")
        argv = ["python3", "-c", "import pathlib,time; print(pathlib.Path('committed.txt').read_text().strip(),"
               "flush=True); time.sleep(90)"]
    if artifact:
        argv = ["python3", "-c", "import os,pathlib; "
                "(pathlib.Path(os.environ['LLMCORE_ARTIFACT_DIR'])/'record.bin').write_bytes("
                "b'\\xff\\0'+pathlib.Path('committed.txt').read_bytes()); raise SystemExit(7)"]
    exact = b"\xff\0approved\n"
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Managed Docker fixture"
        def result(wire):
            if exchange := transport.native_feedback(messages, wire):
                assert len(exchange) == 2
                return json.loads(exchange[1][1])
            return None

        settled = result("docker-wait")
        if settled and not artifact:
            assert settled["state"] == "cancelled"
            return "The managed job was cancelled."
        if artifact and (page := result("docker-tail")):
            assert page["eof"] and base64.b64decode(page["base64"]) == exact[2:]
            return "The original Docker artifact was verified."
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert {"start_managed_job", "read_managed_job", "stop_managed_job", "wait_managed_job"} <= names
        assert ("read_managed_source" in names) is snapshot
        assert ({"list_managed_artifacts", "read_managed_artifact"} <= names) is artifact
        if not (job := result("docker-open")):
            arguments = {"argv": argv, "timeout_seconds": 90}
            if snapshot:
                if not (source := result("docker-source")):
                    return "docker-source", "read_managed_source", {"git_ref": "HEAD", "path": "committed.txt"}
                assert source["revision"] == revision and source["text"] == "approved\n"
                arguments["git_ref"] = "HEAD"
            if artifact:
                arguments["artifacts"] = ["record.bin"]
            return "docker-open", "start_managed_job", arguments
        identity = {field: job[field] for field in ("operation_key", "generation")}
        returned[:] = [job]
        if artifact:
            if not settled:
                return "docker-wait", "wait_managed_job", {**identity, "wait_seconds": 5}
            assert (settled["state"], settled["returncode"]) == ("exited", 7)
            args = {**identity, "path": "record.bin", "encoding": "base64"}
            if not (manifest := result("docker-artifacts")):
                return [
                    ("docker-artifacts", "list_managed_artifacts", identity),
                    ("docker-blob", "read_managed_artifact", {**args, "limit": 2}),
                ]
            [receipt] = manifest["artifacts"]
            assert receipt["sha256"] == hashlib.sha256(exact).hexdigest()
            page = result("docker-blob")
            assert base64.b64decode(page["base64"]) == exact[:2]
            return "docker-tail", "read_managed_artifact", {**args, "offset": page["next_offset"]}
        if stopped := result("docker-stop"):
            assert stopped["cancellation"] == "accepted"
            return "docker-wait", "wait_managed_job", {**identity, "wait_seconds": 5}
        if output := result("docker-read"):
            assert output["text"] == ("approved\n" if snapshot else "/tmp\n")
            return "docker-stop", "stop_managed_job", identity
        return "docker-read", "read_managed_job", identity

    model.answer = answer
    owner = EditorClient(workspace)
    path = workspace / "native-docker-cut"
    patched_env = {} if artifact else {"WAIRU_MANAGED_LEGACY_CATALOG": "workspace" if snapshot else "image"}
    async with acp.spawn_agent_process(
        owner, sys.executable, "-c", _NATIVE_CUT, *command[1:], "acp", cwd=workspace,
        env={**env, "WAIRU_MANAGED_NATIVE_CUT": cut, **patched_env},
        use_unstable_protocol=True,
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
    assert view["target"]["image_id"].startswith("sha256:")
    assert view["target"]["workspace_root"] == ("/llmcore-workspace" if snapshot else "/tmp")
    if snapshot:
        assert view["source"]["revision"] == revision and view["source"]["file_count"] == 2
    if artifact:
        assert view["artifacts"] == ["record.bin"] and view["target"]["artifact_root"] == "/llmcore-artifacts"
    if ssh:
        target = view["target"]["ssh"]
        assert {key: target[key] for key in ("host", "port", "user", "socket_path")} == {
            key: ssh_target[key] for key in ("host", "port", "user", "socket_path")
        }
        known_hosts = await asyncio.to_thread(Path(ssh_target["known_hosts"]).read_bytes)
        assert target["known_hosts_sha256"] == hashlib.sha256(known_hosts).hexdigest()
        assert "identity_file" not in target and "known_hosts" not in target
    key = view["operation_key"]
    scope = ManagedJobScope({"image": IMAGE, **({"ssh": ssh_target} if ssh else {})}, str(workspace), session)
    traces = workspace / "managed-traces"
    traces.mkdir()
    editor = EditorClient(workspace)
    try:
        async with scope.backend() as backend:
            before = await backend.lookup_operation(key)
        assert (before is not None) is (cut == "tool.result")
        if snapshot:
            updated = await asyncio.to_thread(_git_fixture, workspace, b"moved\n")
            assert updated != revision and before.workspace.revision == revision
        if snapshot and not artifact:
            instructions = workspace / "WAIRU.md"
            instructions.write_text("The project instructions changed since the launch review.\n")
            changed = EditorClient(workspace)
            try:
                async with acp.spawn_agent_process(
                    changed, *command, "acp", cwd=workspace, env=env, use_unstable_protocol=True,
                ) as (connection, _):
                    await _initialize(connection)
                    await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                    current_requests = len(model.requests)
                    with pytest.raises(acp.RequestError) as blocked:
                        await _prompt(connection, session, "resume")
                    assert blocked.value.data["state"] == "contract_changed"
                    assert len(model.requests) == current_requests and not changed.permissions
            finally:
                instructions.unlink()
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
            if snapshot:
                assert job["source"] == view["source"]
            assert [permission.title for permission in editor.permissions] == ([] if artifact else ["stop_managed_job"])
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
            if artifact:
                exported = await asyncio.create_subprocess_exec(
                    *command, "jobs", "managed", "--session", session, "export", key, "record.bin", "received.bin",
                    "--generation", job["generation"], cwd=workspace, env=env,
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                )
                _, error = await asyncio.wait_for(exported.communicate(), 20)
                assert exported.returncode == 0, error.decode()
                assert (workspace / "received.bin").read_bytes() == exact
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


async def test_reviewed_docker_source_rejects_moved_ref_before_launch(tmp_path):
    pytest.importorskip("docker")
    revision = await asyncio.to_thread(_git_fixture, tmp_path, b"original\n", initialize=True)
    scope = ManagedJobScope({"image": IMAGE}, str(tmp_path), "session")
    args = {"argv": ["python3", "-c", "raise SystemExit(7)"], "git_ref": "HEAD"}
    review = await scope.prepare("ref-drift", args)
    assert review["source"]["revision"] == revision
    await asyncio.to_thread(_git_fixture, tmp_path, b"moved\n")
    try:
        with pytest.raises(ManagedJobError, match="changed since approval"):
            await scope.launch("ref-drift", args, review)
        restricted = ManagedJobScope({"image": IMAGE, "files_allowed_dirs": [str(tmp_path / "other")]}, str(tmp_path))
        with pytest.raises(PermissionError, match="outside allowed directories"):
            await restricted.prepare("restricted", args)
        async with scope.backend() as backend:
            assert await backend.lookup_operation("ref-drift") is None
    finally:
        async with scope.backend() as backend:
            if job := await backend.lookup_operation("ref-drift"):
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
