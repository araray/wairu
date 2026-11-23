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
from wairu.sessions.swarm_inbox import WorkerInbox, read_message
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")


async def test_socket_avui_broadcast_and_inspect_original_recipients(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.swarm_broadcast import read_broadcast

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["alpha", "beta"],
        "steering": 1, "member_control": 1, "generation_deadline": time.time() + 300,
    })

    def check_and_read():
        with journal.transaction() as db:
            [row] = db.execute("SELECT id FROM swarm_broadcasts WHERE batch=?", (batch.id,)).fetchall()
        receipt = read_broadcast(journal, str(workspace), "owner", batch.id, row["id"])
        assert [target["member"] for target in receipt["recipients"]] == [1, 2]
        for target in receipt["recipients"]:
            message = read_message(journal, str(workspace), "owner", batch.id, target["message_id"])
            assert message["text"] == "Check the updated fixture"
        inbox = WorkerInbox(journal, str(workspace), "owner", batch.id, 1, 1, lambda service: None)
        inbox._record_dispatch(receipt["recipients"][0]["sequence"], {})
        inbox.confirm()
        return f"/broadcast-status {row['id']}\r".encode()

    with TemporaryDirectory(prefix="wairu-sock-") as directory, batch.claim():
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", batch.id, "--socket", str(endpoint)]
            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (b"roster verified", b"\t/broadcast 1 Check the updated fixture\r"),
                    (b"2 queued", check_and_read),
                    (b"1 delivered, 1 queued", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 106), line_input=False,
            )
    assert not (observer / ".local/share/wairu/journal").exists()
    with journal.transaction() as db:
        [row] = db.execute("SELECT id FROM swarm_broadcasts WHERE batch=?", (batch.id,)).fetchall()
    cli = await asyncio.create_subprocess_exec(
        *command[:3], "swarm", "broadcast", batch.id, "Check the updated fixture",
        "--generation", "1", "--parent", "owner", "--broadcast-id", row["id"],
        cwd=workspace, env={**os.environ, "HOME": str(home)}, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(cli.communicate(), timeout=15)
    assert cli.returncode == 0, err.decode()
    assert [target["state"] for target in json.loads(out)["recipients"]] == ["queued", "queued"]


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


async def test_socket_peer_permission_review_recovers_a_lost_grant_reply(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_swarm_peer_wakes import activate, branches, native
    from wairu.sessions.swarm_peer_groups import read_peer_group
    from wairu.sessions.swarm_wake import read_wake

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    scope, budget, group, source, parked = await branches(tmp_path, journal=journal, workspace=str(workspace))
    sender, recipient = f"{source.id}/1", f"{parked.id}/1"
    link = f"/link-peers {sender} {recipient}"
    grant = f"/grant-peer-wake {sender} {recipient} 2 90"
    lose_reply = """
import os
import signal

from wairu.cli.main import main
from wairu.host.service import HostService

original = HostService.call
def lose(self, method, params):
    receipt = original(self, method, params)
    if method == "swarm.peer_authority.apply" and receipt["action"] == "wake":
        os.kill(os.getpid(), signal.SIGKILL)
    return receipt

HostService.call = lose
main()
"""
    with TemporaryDirectory(prefix="wairu-sock-") as directory, ExitStack() as hosts:
        endpoint = Path(directory) / "host.sock"
        first = hosts.enter_context(
            local_host(workspace, home, endpoint, command=(sys.executable, "-c", lose_reply, "host")),
        )

        def review_without_write():
            assert read_peer_group(*scope, group)["links"] == []
            return b"\r"

        def reconnect():
            assert first.wait(timeout=5) < 0
            [saved] = read_peer_group(*scope, group)["wake_grants"]
            assert saved["budget_id"] == budget and saved["activation_limit"] == 2
            hosts.enter_context(local_host(workspace, home, endpoint))
            return b""

        command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                   "swarm", "attach", source.id, "--socket", str(endpoint)]
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"roster verified", f"\t{link}\r".encode()),
                (b"Review peer permission", review_without_write),
                (b"Peer permission review closed", b"\r"),
                (b"Review peer permission", b"\t\r"),
                (b"Peer direction linked", f"{grant}\r".encode()),
                (b"Review peer permission", b"\t\r"),
                (b"action outcome unconfirmed", reconnect),
                (b"roster verified", b"\r"),
                (b"Recover confirmed peer permission", b"\t\r"),
                (b"recorded", b"\x11"),
            ],
            cwd=workspace, dimensions=(26, 90), line_input=False,
        )
    record = read_peer_group(*scope, group)
    assert record["links"] == [{"sender": sender, "recipient": recipient}]
    [saved] = record["wake_grants"]
    assert saved["sender"] == sender and saved["recipient"] == recipient and saved["activation_limit"] == 2
    queued = native(source, group, 1, recipient)
    assert queued["grant_id"] == saved["id"]
    destination = await activate(scope, budget, group, parked, recipient, queued["id"])
    assert read_wake(*scope, queued["id"])["destination"] == destination.id
    assert not (observer / ".local/share/wairu/journal").exists()
