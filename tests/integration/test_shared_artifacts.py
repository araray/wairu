"""Read native workflow publications across companion connections."""

import asyncio
import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_avui_app import run_terminal_case
from tests.unit.test_workflows import plan, step
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal
from wairu.sessions.workflow_plan import PRESENT
from wairu.sessions.workflows import Workflows, WorkflowTools

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")


async def test_readonly_artifact_pages_are_scoped_and_survive_host_restart(tmp_path):
    root, home, viewer = (tmp_path / name for name in ("workspace", "owner", "viewer"))
    for path in (root, home, viewer):
        path.mkdir()
    prefix = b"First verified page\n"
    original = prefix + b"x" * (4095 - len(prefix)) + "é second verified page\n".encode()
    (root / "report.txt").write_bytes(original)
    (root / "empty.txt").touch()
    tools = await WorkflowTools.load(root, {})
    store = Workflows(SessionJournal(home / ".local/share/wairu/journal"), root)
    captures = [
        step("empty", PRESENT, {"path": "empty.txt"}),
        step("report", PRESENT, {"path": "report.txt", "label": "Reviewed report"}),
    ]
    run = store.open(plan(tools, captures))["id"]
    pending = (await store.run(run, tools))["steps"]
    report_id = pending["report"]["call_id"]
    await store.decide(run, pending["report"]["approval"], True)
    await store.run(run, tools)
    env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color"}
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        flags = ["--socket", str(endpoint)]
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root) as host:
                index = await host.artifacts("workflow", run, limit=1)
                (row,) = index["artifacts"]
                assert row["artifact_id"] == report_id and row["state"] == "available"
                assert index["next_after"] is None
                assert {"path", "base64", "head", "tail"}.isdisjoint(row)
                with pytest.raises(HostError) as unsettled:
                    await host.open_artifact("workflow", run, pending["empty"]["call_id"])
                assert unsettled.value.error["code"] == "not_found"
                await store.decide(run, pending["empty"]["approval"], True)
                await store.run(run, tools)
                assert await host.artifacts("workflow", run, through=index["through_seq"], limit=1) == index
                first = await host.artifacts("workflow", run, limit=1)
                second = await host.artifacts("workflow", run, after=first["next_after"], through=first["through_seq"])
                (empty,) = second["artifacts"]
                assert empty["step"] == "empty" and empty["sequence"] > row["sequence"]
                page, raw = await host.open_artifact("workflow", run, empty["artifact_id"])
                assert raw == b"" and page["end"] == page["start"] == 0 and page["next_offset"] is None
                with pytest.raises(HostError) as mismatch:
                    await host.open_artifact("workflow", run, report_id, expected="0" * 64)
                assert mismatch.value.error["code"] == "conflict"
                (root / "report.txt").write_text("Changed source")
                page, payload = await host.open_artifact("workflow", run, report_id, expected=row["sha256"])
                assert payload == original[:4096] and page["next_offset"] == 4096

        with ExitStack() as listeners:
            process = listeners.enter_context(local_host(root, home, endpoint, "--read-only"))
            async with ready_socket(process, endpoint, root) as host:
                assert (await host.open_artifact("workflow", run, report_id, offset=4096))[1] == original[4096:]
                output = await asyncio.to_thread(
                    subprocess.run,
                    [*CLI, "workflow", "output", run, report_id, "--limit", "8", *flags],
                    cwd=root, env=env, capture_output=True, check=True, timeout=20,
                )
                assert json.loads(output.stdout)["sha256"] == row["sha256"]

            loop = asyncio.get_running_loop()
            replacement = None

            async def restart():
                nonlocal replacement
                listeners.close()
                replacement = listeners.enter_context(local_host(root, home, endpoint, "--read-only"))
                async with ready_socket(replacement, endpoint, root):
                    pass

            def next_page_after_restart():
                asyncio.run_coroutine_threadsafe(restart(), loop).result(timeout=15)
                return b"\r"

            await asyncio.to_thread(
                run_terminal_case,
                [*CLI, "workflow", "artifacts", run, *flags, "--tui"],
                env,
                [(b"Reviewed report", b"\r"), (b"First verified page", next_page_after_restart),
                 ("é second verified page".encode(), b"\x1b")],
                cwd=root, dimensions=(24, 80), line_input=False,
            )
            async with ready_socket(replacement, endpoint, root) as host:
                [retained] = home.rglob(f"{report_id}.bin")
                retained.write_bytes(b"!" + original[1:])
                with pytest.raises(HostError) as corrupt:
                    await host.open_artifact("workflow", run, report_id, offset=4096)
                assert corrupt.value.error["code"] == "artifact_invalid"
                retained.unlink()
                with pytest.raises(HostError) as missing:
                    await host.open_artifact("workflow", run, report_id)
                assert missing.value.error["code"] == "artifact_missing"
        with local_host(viewer, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, viewer) as host:
                with pytest.raises(HostError) as foreign:
                    await host.open_artifact("workflow", run, report_id)
                assert foreign.value.error["code"] == "not_found"
    assert not (viewer / ".local/share/wairu/journal").exists()
