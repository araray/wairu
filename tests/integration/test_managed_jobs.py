"""Qualify the packaged Wairu commands against an opt-in local Docker engine."""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.test_process_jobs import until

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
