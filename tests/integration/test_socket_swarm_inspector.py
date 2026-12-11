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
from wairu.sessions.swarm_control import member_stops, read_dispatch_hold
from wairu.sessions.swarm_inbox import WorkerInbox, read_message
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")


async def test_socket_avui_pauses_queued_dispatch_and_resumes_it_from_the_roster(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.host.protocol import HostError
    from wairu.host.service import HostService
    from wairu.sessions.swarm_scheduling import RouteScheduler

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    workspace = str(workspace)
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, workspace, "owner")
    deadline = time.time() + 300
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["alpha", "beta"],
        "member_control": 1, "route_schedule": 1, "generation_deadline": deadline,
    })
    read_only = HostService(journal, workspace, read_only=True)
    assert "swarm.dispatch.set" not in read_only.capabilities
    params = {"batch_id": batch.id, "generation": 1, "pause": True}
    with pytest.raises(HostError, match="read-only"):
        read_only.call("swarm.dispatch.set", params)

    scheduler = RouteScheduler(journal, workspace)
    scheduler.set_capacity("fixture", 1, ["primary"], account=True)
    with TemporaryDirectory(prefix="wairu-sock-") as directory, batch.claim():
        await batch.member_event(1, None)
        await batch.member_event(2, None)
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        first = scheduler.bind(batch.id, 1, 1, deadline)
        second = scheduler.bind(batch.id, 1, 2, deadline)
        assert scheduler.poll("lead", first, "primary", "chat") == 0
        assert scheduler.poll("queued", second, "primary", "chat") > 0
        endpoint = Path(directory) / "host.sock"
        with local_host(Path(workspace), home, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", batch.id, "--socket", str(endpoint)]

            def check_hold_and_continue():
                [route] = scheduler.snapshot(batch.id, 1)
                assert route["active_members"] == [1] and route["held_members"] == [2]
                assert read_dispatch_hold(journal, batch.id) is not None
                scheduler.finish("lead", "completed")
                assert scheduler.poll("queued", second, "primary", "chat") > 0
                return b"P"

            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [(b"roster verified", b"\x1b[B\x1b[B\r"),
                 (b"waiting for provider", b"P"),
                 ((b"dispatch held", b"Dispatch paused."), check_hold_and_continue),
                 (b"hold cleared.", b"\x11")],
                cwd=workspace, dimensions=(24, 100), line_input=False,
            )
        assert read_dispatch_hold(journal, batch.id) is None
        assert scheduler.poll("queued", second, "primary", "chat") == 0
        scheduler.finish("queued", "completed")
        with pytest.raises(HostError, match="Stale generation"):
            HostService(journal, workspace).call("swarm.dispatch.set", {**params, "generation": 2})


async def test_socket_avui_stops_marked_members_with_one_generation_request(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.host.protocol import HostError
    from wairu.host.service import HostService

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["alpha", "beta", "gamma"],
        "member_control": 1, "generation_deadline": time.time() + 300,
    })
    params = {"batch_id": batch.id, "generation": 1, "members": None}
    read_only = HostService(journal, str(workspace), read_only=True)
    with pytest.raises(HostError, match="read-only"):
        read_only.call("swarm.stop.members", params)
    assert not member_stops(journal, str(workspace), batch.id)

    with TemporaryDirectory(prefix="wairu-sock-") as directory, batch.claim():
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", batch.id, "--socket", str(endpoint)]

            def stop_all():
                assert set(member_stops(journal, str(workspace), batch.id)) == {(1, 1), (1, 2)}
                return b"\t/stop 1 all\r"

            def open_timeline():
                assert set(member_stops(journal, str(workspace), batch.id)) == {(1, 1), (1, 2), (1, 3)}
                return b"/timeline 2\r"

            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [(b"roster verified", b"\x1b[B \x1b[B c"),
                 (b"stop requested for members 1, 2", stop_all),
                 (b", 3", open_timeline),
                 ((b"Swarm timeline", b"Stop requested", b"member 2"), b"\x1b"),
                 (b"beta", b"\x11")],
                cwd=workspace, dimensions=(24, 110), line_input=False,
            )
            assert set(member_stops(journal, str(workspace), batch.id)) == {(1, 1), (1, 2), (1, 3)}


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


@pytest.mark.parametrize("move_during_compose", [False, True])
async def test_socket_avui_messages_the_selected_workers_pinned_head(tmp_path, move_during_compose):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_swarm_addresses import continuation, open_batch
    from wairu.sessions.swarm_addresses import read_worker_message

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    origin = await open_batch(journal, workspace=str(workspace))
    worker = f"{origin.id}/1"
    successor = SwarmReceipts(journal, str(workspace), origin.parent)
    await successor.record("open", "batch.opened", continuation(origin, worker))
    target = f"{successor.id}/1"
    moved = SwarmReceipts(journal, str(workspace), origin.parent)
    loop = asyncio.get_running_loop()

    def type_message():
        if move_during_compose:
            transfer = asyncio.run_coroutine_threadsafe(
                moved.record("open", "batch.opened", continuation(successor, worker)), loop,
            )
            transfer.result(timeout=5)
        return b"Review the revised evidence\r"

    def confirm_and_inspect():
        [message] = read_swarm(journal, str(workspace), successor.id)["members"][0]["messages"]
        inbox = WorkerInbox(journal, str(workspace), origin.parent, successor.id, 1, 1, lambda service: None)
        inbox._record_dispatch(message["sequence"], {})
        inbox.confirm()
        return b"\ti"

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", origin.id, "--socket", str(endpoint)]
            actions = [(b"roster verified", b"\x1b[Bm"), (f"Message to {target}".encode(), type_message)]
            if move_during_compose:
                actions.append((b"Stale worker address", b"\x11"))
            else:
                actions.extend([(b"Queued message", confirm_and_inspect),
                                ((b"Worker messages", b"Confirmed in generation 1"), b"\x1b"),
                                (b"Stop selected member", b"\x11")])
            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                actions,
                cwd=workspace, line_input=False,
            )

    assert not read_swarm(journal, str(workspace), origin.id)["members"][0].get("messages")
    messages = read_swarm(journal, str(workspace), successor.id)["members"][0].get("messages", [])
    if move_during_compose:
        assert messages == []
        assert not read_swarm(journal, str(workspace), moved.id)["members"][0].get("messages")
    else:
        [message] = messages
        receipt = read_worker_message(journal, str(workspace), origin.parent, worker, message["client_message_id"])
        assert receipt["text"] == "Review the revised evidence" and receipt["target"] == target
    assert not (observer / ".local/share/wairu/journal").exists()


async def test_socket_avui_queues_wake_from_the_selected_parked_worker(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_swarm_peer_wakes import branches
    from wairu.sessions.swarm_wake import list_wakes

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    scope, _, _, _, parked = await branches(tmp_path, journal=journal, workspace=str(workspace))
    worker = f"{parked.id}/1"
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", parked.id, "--socket", str(endpoint)]
            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [(b"roster verified", b"\x1b[Bm"),
                 (f"Wake instruction for {worker}".encode(), b"Read the latest check\r"),
                 (b"queued", b"\x11")],
                cwd=workspace, line_input=False,
            )
    [wake] = list_wakes(*scope)
    assert wake["source"] == wake["worker_id"] == worker
    assert wake["source_generation"] == 1 and wake["state"] == "queued"
    assert wake["destination"] is None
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
                    ((b"roster verified", b"/usage", b"/tree", b"/address WORKER"), b"l"),
                    (f"Wake #{peer['sequence']}".encode(), b"\t\r"),
                    (b"Latest]", b"\x1b"),
                    (b"Read-only roster", b"\t/stop 1 all\r"),
                    (b"This attachment cannot issue that action", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
            async with attach_host(endpoint, workspace=str(workspace)) as client:
                assert "swarm.wake.history" in client.hello["capabilities"] and "swarm.wake" not in client.hello["capabilities"]
                assert not member_stops(journal, str(workspace), parked.id)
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


async def test_socket_swarm_keeps_the_selected_result_across_host_restart(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.host.protocol import HostError
    from wairu.host.service import HostService
    from wairu.sessions.swarm_view import SWARM_RESULT_READ, WorkerResultRef
    from wairu.subagents import SubagentResult

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Saved reviews", "items": ["alpha"],
    })
    first = "First sealed finding.\n"
    report = first.ljust(1800, "x") + "Older report tail."
    await batch.member_event(1, None)
    await batch.member_event(1, SubagentResult(
        summary=report, error="Verifier stopped.", cost_usd=0.0001, priced_calls=1,
        reported_fees_usd=0.00043, fee_calls=1, metered_calls=1,
    ))
    ref = WorkerResultRef(batch.id, 1, 1, batch.tail)
    await batch.record("close", "batch.closed", {"state": "partial"})
    scope = {**ref.coordinates(), "page": 2}
    with pytest.raises(HostError, match="Unknown stream in this workspace"):
        HostService(journal, str(observer), read_only=True).call(SWARM_RESULT_READ, scope)
    with pytest.raises(HostError, match="refused the requested operation"):
        HostService(journal, str(workspace), read_only=True).call(SWARM_RESULT_READ, {**scope, "receipt": ref.receipt + 1})
    host = HostService(journal, str(workspace), read_only=True)
    summary = host.call(SWARM_RESULT_READ, {**scope, "page": 1})
    assert "Estimated cost" not in summary["text"]
    assert "$0.000100" in summary["usage_detail"] and "$0.000430" in summary["usage_detail"]
    assert "usage_detail" not in host.call(SWARM_RESULT_READ, scope)

    async def retry():
        batch.generation = 2
        await batch.record("resume", "batch.resumed", {"ordinals": [1]})
        await batch.member_event(1, SubagentResult(ok=True, summary="New generation finding."))
        await batch.record("close", "batch.closed", {"state": "completed"})

    loop = asyncio.get_running_loop()
    with TemporaryDirectory(prefix="wairu-sock-") as directory, ExitStack() as hosts:
        endpoint = Path(directory) / "host.sock"
        original = hosts.enter_context(local_host(workspace, home, endpoint, "--read-only"))

        def disconnect():
            original.kill()
            assert original.wait(timeout=5) < 0
            asyncio.run_coroutine_threadsafe(retry(), loop).result(timeout=5)
            return b"\x1bOC"

        def restart():
            hosts.enter_context(local_host(workspace, home, endpoint, "--read-only"))
            return b""

        command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                   "swarm", "attach", batch.id, "--socket", str(endpoint)]
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"roster verified", b"\x1bOBo"),
                ((b"First sealed finding.", b"Provider fees"), disconnect),
                (b"Cannot read result page", restart),
                (b"Shared host reconnected", b"\x1bOC"),
                (b"Older report tail.", b"t"),
                ((b"Swarm timeline", b"Member start \xc2\xb7 batch #2"), b"\x1b"),
                (b"Older report tail.", b"\x1b"),
                (b"o Result", b"o"),
                (b"New generation finding.", b"["),
                (b"First sealed finding.", b"\x1b"),
                (b"o Result", b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 106), line_input=False,
        )
    assert not (observer / ".local/share/wairu/journal").exists()


async def test_socket_swarm_inspects_usage_and_unconfirmed_holds_on_a_read_only_host(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from llmcore.routing.reservations import SpendQuote

    from tests.integration.test_companion_socket import ready_socket
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.host.protocol import HostError
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_streams import RecordedWorker
    from wairu.sessions.swarm_usage import read_swarm_usage

    workspace, home, observer = (tmp_path / name for name in ("workspace", "host", "observer"))
    workspace.mkdir()
    observer.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    ledger = BudgetLedger(journal, str(workspace))
    budget = ledger.create(150_000_000, 10)
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["known", "unknown"],
        "budget_id": budget,
    })
    elsewhere = SwarmReceipts(journal, str(observer), "owner")
    await elsewhere.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Outside scope", "items": ["outside"],
    })
    quote = SpendQuote("deepseek", "review-model", "fixture", 20, 10, 1_000_000, 2_000_000,
                       configured_instance="review-account")
    for member, receipt in ((1, {"prompt_tokens": 5, "completion_tokens": 2}), (2, None)):
        await batch.member_event(member, None, stream_origin=1 if member == 1 else None)
        owner = f"swarm/{batch.id}/generation/1/member/{member}"
        attempt = f"review-attempt-{member}"
        ledger.reserve(budget, owner, attempt, quote, dispatch=True)
        ledger.finish(budget, owner, attempt, receipt, "review-model")
    worker = RecordedWorker(journal, str(workspace), "owner", batch.id, 1, 1, 1, budget, None)
    scope = {"workspace": str(workspace), "parent": "owner", "stream": worker.turn_id(0), "category": "swarm-turn"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={
        "worker": worker.turn_identity(0, None), "llmcore_session_id": worker.session, "budget_id": budget,
    })
    journal.append(**scope, expected_tail=1, command="result", kind="tool.result", body={
        "step": 0, "executed": True, "result": {
            "tool_name": "read_file_lines", "call_id": "read", "success": True,
            "result": {"error": "PRIVATE_READ_ERROR"},
        },
    })
    journal.append(**scope, expected_tail=2, command="reject", kind="attempt.settled", body={
        "step": 1, "tool_round_rejected": True,
        "tool_rejection": {"reason": "malformed", "repair": False, "detail": "PRIVATE_PROPOSAL_ERROR"},
    })

    before = ledger.status(budget, attempts=True)
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as client:
                assert {"swarm.usage", "swarm.usage.page"} <= set(client.hello["capabilities"])
                report = await client.read_swarm_usage(batch.id)
                assert report == read_swarm_usage(journal, str(workspace), batch.id)
                assert (report["settled"], report["held"], report["unconfirmed_hold"]) == (9_000_000, 40_000_000, 40_000_000)
                assert (report["usage_samples"], report["input_tokens"], report["output_tokens"]) == (1, 5, 2)
                assert report["tool_results"] == {
                    "coverage": {"started_assignments": 2, "assignments_with_journals": 1},
                    "outcomes": {"failed": 1},
                    "by_tool": [{"tool": "read_file_lines", "outcomes": {"failed": 1}}],
                }
                assert "PRIVATE_READ_ERROR" not in json.dumps(report)
                assert report["tool_proposal_rejections"] == {
                    "count": 1, "inline_repair_admissions": 0, "by_reason": {"malformed": 1},
                    "by_tool": [{"tool": "unspecified", "reasons": {"malformed": 1}}],
                }
                assert "PRIVATE_PROPOSAL_ERROR" not in json.dumps(report)
                selected = await client.read_swarm_usage(batch.id, member=2, generation=1, details=True)
                [entry] = selected["attempts"]
                assert entry["usage"] is None and entry["configured_instance"] == "review-account"
                assert entry["state"] == "unknown" and entry["id"] == "review-attempt-2"
                assert selected["tool_results"]["outcomes"] == {}
                assert selected["tool_results"]["coverage"]["assignments_with_journals"] == 0
                assert "tool_proposal_rejections" not in selected
                with pytest.raises(HostError) as out_of_scope:
                    await client.read_swarm_usage(elsewhere.id)
                assert out_of_scope.value.error["code"] == "not_found"
                with pytest.raises(HostError) as invalid:
                    await client.call("swarm.usage", batch_id=batch.id, details=1)
                assert invalid.value.error["code"] == "invalid_params"

            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "swarm", "attach", batch.id, "--socket", str(endpoint)]
            await asyncio.to_thread(
                run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [(b"roster verified", b"\t/usage --member 2 --generation 1 --attempts\r"),
                 ((b"review-account:review-model", b"Home/End"), b"\x1b"), (b"Read-only roster", b"\x11")],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
    assert ledger.status(budget, attempts=True) == before
    assert not (observer / ".local/share/wairu/journal").exists()

    from base64 import b64decode

    from wairu.host import service as host_service

    monkeypatch.setattr(host_service, "VIEW_CHUNK", 256)
    host = host_service.HostService(journal, str(workspace), read_only=True)
    page = host.call("swarm.usage", {"batch_id": batch.id})
    assert page["next_offset"] is not None
    ledger.finish(budget, f"swarm/{batch.id}/generation/1/member/2", "review-attempt-2",
                  {"prompt_tokens": 1, "completion_tokens": 1}, "review-model")
    chunks = [b64decode(page["data"])]
    while (offset := page["next_offset"]) is not None:
        page = host.call("swarm.usage.page", {"snapshot_id": page["snapshot_id"], "offset": offset})
        chunks.append(b64decode(page["data"]))
    assert json.loads(b"".join(chunks)) == report
    assert read_swarm_usage(journal, str(workspace), batch.id)["held"] == 0


@pytest.mark.parametrize(("receipt_lookup", "journal_busy", "retry_limit"),
                         [(True, False, None), (True, True, None), (True, True, 0), (False, False, None)],
                         ids=["read-only-lookup", "read-only-busy", "retries-disabled", "legacy-host"])
async def test_socket_peer_permission_review_recovers_a_lost_grant_reply(tmp_path, receipt_lookup, journal_busy, retry_limit):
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
    reconnect_actions = tmp_path / "reconnect-actions"
    audit_reconnect = f"""
from pathlib import Path
import sqlite3

from wairu.cli.main import main
from wairu.host.service import HostService

initialize = HostService.__init__
def setup(self, *args, **kwargs):
    initialize(self, *args, **kwargs)
    if not {receipt_lookup!r}:
        self.capabilities = tuple(method for method in self.capabilities if method != "swarm.peer_authority.receipt")

original = HostService._dispatch
def audit(self, method, params):
    if method in ("swarm.peer_authority.apply", "swarm.peer_authority.receipt"):
        actions = Path({str(reconnect_actions)!r})
        first_lookup = not actions.exists()
        with actions.open("a") as log:
            print(method, file=log)
        if {journal_busy!r} and first_lookup:
            raise sqlite3.OperationalError("journal is temporarily busy")
    return original(self, method, params)

HostService.__init__ = setup
HostService._dispatch = audit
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

        def grant_after_link():
            assert read_peer_group(*scope, group)["links"] == [{"sender": sender, "recipient": recipient}]
            return f"{grant}\r".encode()

        def reconnect():
            assert first.wait(timeout=5) < 0
            [saved] = read_peer_group(*scope, group)["wake_grants"]
            assert saved["budget_id"] == budget and saved["activation_limit"] == 2
            flags = ("--read-only",) if receipt_lookup else ()
            hosts.enter_context(local_host(workspace, home, endpoint, *flags,
                                           command=(sys.executable, "-c", audit_reconnect, "host")))
            return b""

        command = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
        if retry_limit is not None:
            config = tmp_path / "observer.toml"
            config.write_text(f"[wairu.interactive]\npeer_receipt_retries = {retry_limit}\n")
            command.extend(("--config", str(config)))
        command.extend(("swarm", "attach", source.id, "--socket", str(endpoint)))
        manual_retry = [] if receipt_lookup else [
            (b"roster verified", b"\r"),
            (b"Recover confirmed peer permission", b"\t\r"),
        ]
        await asyncio.to_thread(
            run_terminal_case, command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"roster verified", f"\t{link}\r".encode()),
                (b"Review peer permission", review_without_write),
                (b"Peer permission review closed", b"\r"),
                (b"Review peer permission", b"\t\r"),
                # The terminal's differential redraw can retain the existing "Peer " cells.
                (b"direction linked", grant_after_link),
                (b"Review peer permission", b"\t\r"),
                (b"action outcome unconfirmed", reconnect),
                *manual_retry,
                (b"Peer confirmation unconfirmed" if retry_limit == 0 else b"recorded", b"\x11"),
            ],
            cwd=workspace, dimensions=(26, 90), line_input=False,
        )
    method = "swarm.peer_authority.receipt" if receipt_lookup else "swarm.peer_authority.apply"
    expected_lookups = 2 if journal_busy and retry_limit is None else 1
    assert reconnect_actions.read_text().splitlines() == [method] * expected_lookups
    record = read_peer_group(*scope, group)
    assert record["links"] == [{"sender": sender, "recipient": recipient}]
    [saved] = record["wake_grants"]
    assert saved["sender"] == sender and saved["recipient"] == recipient and saved["activation_limit"] == 2
    queued = native(source, group, 1, recipient)
    assert queued["grant_id"] == saved["id"]
    destination = await activate(scope, budget, group, parked, recipient, queued["id"])
    assert read_wake(*scope, queued["id"])["destination"] == destination.id
    assert not (observer / ".local/share/wairu/journal").exists()
