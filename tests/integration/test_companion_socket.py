"""Drive the installed companion endpoint through connection and process cuts."""

import asyncio
import json
import os
import socket
import stat
import subprocess
import sys
from base64 import b64decode
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from wairu.host.client import HostConnectionError, attach_host
from wairu.host.protocol import MAX_FRAME, HostError
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")

COMMAND = (sys.executable, "-c", "from wairu.cli.main import main; main()", "host")


@contextmanager
def local_host(workspace, home, endpoint, *flags, command=COMMAND):
    with subprocess.Popen(
        [*command, "--socket", str(endpoint), *flags], cwd=workspace,
        env={**os.environ, "HOME": str(home)}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    ) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


@asynccontextmanager
async def ready_socket(process, endpoint, workspace):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 12
    while True:
        try:
            peer = attach_host(endpoint, workspace=workspace, request_timeout=2)
            client = await peer.__aenter__()
        except (OSError, HostConnectionError):
            if process.poll() is not None:
                pytest.fail(process.stderr.read().decode(errors="replace"))
            assert loop.time() < deadline, "Companion host did not listen"
            await asyncio.sleep(0.025)
        else:
            break
    try:
        yield client
    finally:
        await peer.__aexit__(None, None, None)


async def test_socket_reconnect_preserves_scope_and_survives_host_death(tmp_path):
    workspace, home = tmp_path / "project", tmp_path / "home"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    turn = uuid4().hex
    for seq in (1, 2):
        journal.append(
            stream=turn, workspace=str(workspace), parent="owner", category="coding",
            expected_tail=seq - 1, command=str(seq), kind="test.committed", body={"private": "marker"},
        )
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as first, attach_host(endpoint) as second:
                assert first.hello["instance_id"] == second.hello["instance_id"]
                instance = first.hello["instance_id"]
                assert stat.S_IMODE(endpoint.stat().st_mode) == 0o600
                cursor = await first.call("session.read", turn_id=turn, limit=1)
                assert cursor["next_after"] == 1
                with pytest.raises(HostError, match="read-only"):
                    await second.call("swarm.stop", batch_id=turn, member=1, generation=1)
                with pytest.raises(HostConnectionError, match="different workspace"):
                    async with attach_host(endpoint, workspace=tmp_path):
                        pytest.fail("A mismatched workspace attached")

                reader, writer = await asyncio.open_unix_connection(endpoint)
                try:
                    writer.write(b" " * MAX_FRAME + b"\n")
                    await writer.drain()
                    response = json.loads(await asyncio.wait_for(reader.readline(), 3))
                    assert response["error"]["code"] == "invalid_frame"
                    assert await asyncio.wait_for(reader.read(), 3) == b""
                finally:
                    writer.close()
                    with suppress(ConnectionResetError):
                        await writer.wait_closed()
                assert (await second.call("session.list"))["streams"][0]["tail"] == 2
                inode = endpoint.stat().st_ino
                with local_host(workspace, home, endpoint) as competing:
                    assert await asyncio.to_thread(competing.wait, 8) == 1
                    assert "already owns" in competing.stderr.read().decode()
                assert endpoint.stat().st_ino == inode
                process.kill()
                assert await asyncio.to_thread(process.wait, 8) < 0
                with pytest.raises(HostConnectionError):
                    await first.call("session.read", turn_id=turn)
        assert endpoint.exists()

        with local_host(workspace, home, endpoint) as successor:
            async with ready_socket(successor, endpoint, workspace) as client:
                assert client.hello["instance_id"] != instance
                remaining = await client.call("session.read", turn_id=turn, after_seq=cursor["next_after"])
                assert [row["seq"] for row in remaining["events"]] == [2]
                successor.terminate()
                assert await asyncio.to_thread(successor.wait, 8) == 0
        assert not endpoint.exists()


def test_socket_refuses_to_replace_an_unrelated_path(tmp_path):
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        endpoint.write_text("existing file")
        with local_host(tmp_path, tmp_path, endpoint) as process:
            assert process.wait(timeout=8) == 1
            assert "unrecognized file" in process.stderr.read().decode()
        assert endpoint.read_text() == "existing file"


async def test_swarm_view_pages_freeze_full_roster_per_connection(tmp_path):
    workspace, home = tmp_path / "project", tmp_path / "home"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review all 128 assignments",
        "items": [f"worker {ordinal} " + "診" * 1100 for ordinal in range(1, 129)],
        "member_control": 1,
    })
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with batch.claim(), local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as first, attach_host(endpoint) as second:
                page = await first.call("swarm.view", batch_id=batch.id)
                key = page["snapshot_id"]
                assert page["size"] > MAX_FRAME and page["next_offset"] is not None
                with pytest.raises(HostError) as foreign:
                    await second.call("swarm.view.page", snapshot_id=key, offset=page["next_offset"])
                assert foreign.value.error["code"] == "snapshot_gone"
                await batch.member_event(128, None)
                fresh = await second.read_swarm_view(batch.id)
                assert fresh["nodes"][-1]["state"] == "started"
                result = bytearray()
                while True:
                    assert page["offset"] == len(result) and page["snapshot_id"] == key
                    result.extend(b64decode(page["data"], validate=True))
                    if page["next_offset"] is None:
                        break
                    page = await first.call("swarm.view.page", snapshot_id=key, offset=page["next_offset"])
                frozen = json.loads(result)
                assert frozen["through_seq"] == 1 < fresh["through_seq"]
                assert frozen["nodes"][-1]["state"] == "queued"
                assert len(frozen["nodes"]) == len(fresh["nodes"]) == 129
                assert fresh["nodes"][-1]["id"] == f"{batch.id}/128"
