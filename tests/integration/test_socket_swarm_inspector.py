"""A real AVUI terminal follows a swarm across shared-host restarts."""

import asyncio
import json
import os
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_companion_socket import local_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_control import member_stops
from wairu.sessions.swarm_inbox import read_message
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")


async def test_socket_attachment_keeps_selection_and_draft_across_generation_change(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    live = {"steering": 1, "member_control": 1, "generation_deadline": time.time() + 300}
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["alpha", "beta"], **live,
    })
    await batch.member_event(2, None)
    loop = asyncio.get_running_loop()
    with TemporaryDirectory(prefix="wairu-sock-") as directory, ExitStack() as hosts, batch.claim():
        endpoint = Path(directory) / "host.sock"
        original = hosts.enter_context(local_host(workspace, home, endpoint))

        def disconnect():
            original.kill()
            assert original.wait(timeout=5) < 0
            return b""

        def restart():
            assert not member_stops(journal, str(workspace), batch.id)
            assert not read_swarm(journal, str(workspace), batch.id)["members"][1].get("messages")
            batch.generation = 2
            updated = asyncio.run_coroutine_threadsafe(
                batch.record("resume", "batch.resumed", {"ordinals": [2], "retry_unknown": False, **live}), loop,
            )
            updated.result(timeout=5)
            hosts.enter_context(local_host(workspace, home, endpoint))
            return b""

        command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                   "swarm", "attach", batch.id, "--socket", str(endpoint)]
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"roster verified", b"\x1bOB\x1bOB\t1 2 Keep the exact draft"),
                (b"Keep the exact draft", disconnect),
                (b"unavailable", b"\r"),
                (b"Roster unavailable", restart),
                (b"roster verified", b"\r"),
                (b"Member is unavailable", b"\x1b[H\x1b[3~2\r"),
                (b"Queued message", b"\tc"),
                (b"Stop requested for member 2", b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 80), line_input=False,
        )
    roster = read_swarm(journal, str(workspace), batch.id)
    assert not roster["members"][0].get("messages")
    [message] = roster["members"][1]["messages"]
    receipt = read_message(journal, str(workspace), "owner", batch.id, message["message_id"])
    assert receipt["text"] == "Keep the exact draft" and receipt["generation"] == 2
    assert set(member_stops(journal, str(workspace), batch.id)) == {(2, 2)}
    assert not (observer / ".local/share/wairu/journal").exists()


async def test_socket_swarm_opens_wake_pages_on_a_read_only_host(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_swarm_peer_wakes import authorize, branches, native
    from wairu.host.client import attach_host
    from wairu.sessions.swarm_peer_wakes import revoke_peer_wake
    from wairu.sessions.swarm_wake import request_wake
    from wairu.sessions.swarm_wake_history import PAGE_SIZE

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    scope, _, group, source, parked = await branches(tmp_path, journal=journal, workspace=str(workspace))
    target = f"{parked.id}/1"
    owner = request_wake(*scope, target, target, 1, "original", "instruction kept in journal")
    for ordinal in range(PAGE_SIZE - 1):
        request_wake(*scope, target, target, 1, f"follow-up-{ordinal}", "more private instruction")
    grant = authorize(scope, group, source, 1, target)
    peer = native(source, group, 1, target, text="private peer instruction")
    revoke_peer_wake(*scope, group, grant["id"])

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only"):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", parked.id, "--socket", str(endpoint)]
            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (b"roster verified", b"l"),
                    (f"Wake #{peer['sequence']}".encode(), b"\t\r"),
                    (b"Latest]", b"\x1b"),
                    (b"Stop selected member", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
            async with attach_host(endpoint, workspace=str(workspace)) as client:
                assert "swarm.wake.history" in client.hello["capabilities"] and "swarm.wake" not in client.hello["capabilities"]
                page = await client.call("swarm.wake.history", batch_id=parked.id)
                assert page["entries"][0]["state"] == "blocked" and page["entries"][0]["id"] == peer["id"]
                assert "private peer instruction" not in str(page)
                older = await client.call("swarm.wake.history", batch_id=parked.id, before=page["next_before"])
                assert [row["id"] for row in older["entries"]] == [owner["id"]]
                cli = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", "from wairu.cli.main import main; main()",
                    "swarm", "wake-history", parked.id, "--before", str(page["next_before"]),
                    cwd=workspace, env={**os.environ, "HOME": str(home)},
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(cli.communicate(), timeout=10)
                assert cli.returncode == 0, stderr.decode(errors="replace")
                assert json.loads(stdout) == older
    assert not (observer / ".local/share/wairu/journal").exists()
