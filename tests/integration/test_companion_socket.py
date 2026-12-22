"""Drive the installed companion endpoint through connection and process cuts."""

import asyncio
import json
import os
import socket
import stat
import subprocess
import sys
from base64 import b64decode, b64encode
from contextlib import asynccontextmanager, contextmanager, suppress
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu.host.client import HostClient, HostConnectionError, attach_host, connect_host
from wairu.host.protocol import MAX_FRAME, TRANSCRIPT_TEXT_LIMIT, HostError
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")

COMMAND = (sys.executable, "-c", "from wairu.cli.main import main; main()", "host")


@contextmanager
def local_host(workspace, home, endpoint, *flags, command=COMMAND, env=None):
    with subprocess.Popen(
        [*command, "--socket", str(endpoint), *flags], cwd=workspace,
        env={**(os.environ if env is None else env), "HOME": str(home)},
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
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
async def ready_socket(process, endpoint, workspace, *, request_timeout=2):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 12
    while True:
        try:
            peer = attach_host(endpoint, workspace=workspace, request_timeout=request_timeout)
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


async def test_socket_attach_preserves_cancellation_as_connection_completes(monkeypatch):
    from wairu.host import local_socket

    loop = asyncio.get_running_loop()
    connecting, closed = asyncio.Event(), asyncio.Event()
    ready = loop.create_future()
    writer = SimpleNamespace(get_extra_info=lambda name: None, close=closed.set, wait_closed=closed.wait)

    async def dial(*args, **kwargs):
        connecting.set()
        return await ready

    async def negotiate(self):
        await asyncio.sleep(0)

    async def attach():
        async with attach_host("\0fixture"):
            pytest.fail("A cancelled socket attachment yielded a client")

    monkeypatch.setattr(asyncio, "open_unix_connection", dial)
    monkeypatch.setattr(local_socket, "is_owner", lambda peer: True)
    monkeypatch.setattr(HostClient, "negotiate", negotiate)

    task = asyncio.create_task(attach())
    await connecting.wait()
    ready.set_result((asyncio.StreamReader(), writer))
    loop.call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


@pytest.mark.parametrize("nested", [False, True], ids=["standard-path", "long-path"])
async def test_socket_reconnect_preserves_scope_and_survives_host_death(tmp_path, nested):
    from wairu.host.local_socket import local_socket_path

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
        folder = Path(directory)
        if nested:
            folder /= "reviews-" + "é" * 56
            folder.mkdir(mode=0o700)
        endpoint = folder / "host.sock"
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

                with local_socket_path(endpoint) as address:
                    reader, writer = await asyncio.open_unix_connection(address)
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


async def test_failed_inspection_returns_an_error_and_keeps_the_socket_open(tmp_path):
    source = """
from wairu.cli.main import main
from wairu.host.service import HostService

dispatch = HostService._dispatch

def fail(self, method, params):
    if method in ("swarm.tree", "swarm.stop"):
        raise TypeError("private fixture diagnostic")
    return dispatch(self, method, params)

HostService._dispatch = fail
main()
"""
    command = [sys.executable, "-c", source, "host"]
    batch = uuid4().hex
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint, command=command) as process:
            async with ready_socket(process, endpoint, tmp_path) as client:
                with pytest.raises(HostError) as failure:
                    await client.call("swarm.tree", batch_id=batch)
                assert failure.value.error == {
                    "code": "internal_error", "message": "The host could not complete this inspection",
                }
                assert await client.call("session.list") == {"streams": []}
                with pytest.raises(HostConnectionError):
                    await client.call("swarm.stop", batch_id=batch, member=1, generation=1)


@pytest.mark.parametrize("nested", [False, True], ids=["standard-path", "long-path"])
def test_socket_refuses_to_replace_an_unrelated_path(tmp_path, nested):
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        folder = Path(directory)
        if nested:
            folder /= "reviews-" + "é" * 56
            folder.mkdir(mode=0o700)
        endpoint = folder / "host.sock"
        endpoint.write_text("existing file")
        with local_host(tmp_path, tmp_path, endpoint) as process:
            assert process.wait(timeout=8) == 1
            assert "unrecognized file" in process.stderr.read().decode()
        assert endpoint.read_text() == "existing file"


@pytest.mark.parametrize(("case", "expected"), [
    ("long-leaf", "Unix socket filename is too long"),
    ("symlink-parent", "socket directory must be owned by this user and private"),
    ("public-parent", "socket directory must be owned by this user and private"),
])
def test_long_socket_path_refusals_leave_no_lock_or_socket(tmp_path, case, expected):
    target = tmp_path / "private-directory"
    target.mkdir(mode=0o700)
    path = tmp_path / ("nested-review-" * 9)
    if case == "symlink-parent":
        path.symlink_to(target, target_is_directory=True)
    else:
        path.mkdir(mode=0o700)
        if case == "public-parent":
            path.chmod(0o755)
    name = "review-" + "é" * 58 + ".sock" if case == "long-leaf" else "host.sock"
    with local_host(tmp_path, tmp_path, path / name) as process:
        assert process.wait(timeout=8) == 1
        assert expected in process.stderr.read().decode()
    assert list(path.iterdir()) == []


def test_long_socket_path_requires_a_reachable_descriptor_directory(tmp_path, monkeypatch):
    from wairu.host import local_socket

    private = tmp_path / ("nested-review-" * 9)
    private.mkdir(mode=0o700)
    monkeypatch.setattr(local_socket, "_FD_DIRECTORY", tmp_path / "missing")
    with pytest.raises(ValueError, match="requires /proc/self/fd"):
        with local_socket.local_socket_path(private / "host.sock", listener=True):
            pytest.fail("A missing descriptor directory yielded a socket address")
    assert list(private.iterdir()) == []


async def test_long_socket_shutdown_removes_its_own_inode_after_directory_move(tmp_path):
    private = tmp_path / ("nested-review-" * 9)
    private.mkdir(mode=0o700)
    endpoint = private / "host.sock"
    moved = tmp_path / "moved"
    with local_host(tmp_path, tmp_path, endpoint, "--read-only") as process:
        async with ready_socket(process, endpoint, tmp_path) as client:
            private.rename(moved)
            private.mkdir(mode=0o700)
            endpoint.write_text("different file")
            assert client.hello["workspace"] == str(tmp_path)
            assert (moved / endpoint.name).is_socket()
            process.terminate()
            assert await asyncio.to_thread(process.wait, 8) == 0
    assert not (moved / endpoint.name).exists()
    assert (moved / (endpoint.name + ".lock")).is_file()
    assert endpoint.read_text() == "different file"


async def test_socket_shutdown_returns_the_admitted_reply_and_skips_the_next_frame(tmp_path):
    from wairu.host.local_socket import local_socket_path

    command = """
from pathlib import Path
from time import monotonic, sleep

from wairu.cli.main import main
from wairu.host.service import HostService

dispatch = HostService._dispatch

def paused(self, method, params):
    if method == "session.list":
        Path("request-admitted").touch()
        deadline = monotonic() + 30
        while not Path("release-request").exists():
            if monotonic() >= deadline:
                raise TimeoutError("fixture never released the request")
            sleep(0.02)
    elif method == "swarm.list":
        Path("next-request-dispatched").touch()
    return dispatch(self, method, params)

HostService._dispatch = paused
main()
"""
    release = tmp_path / "release-request"
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint, "--read-only",
                        command=(sys.executable, "-c", command, "host")) as process:
            async with ready_socket(process, endpoint, tmp_path):
                with local_socket_path(endpoint) as address:
                    reader, writer = await asyncio.open_unix_connection(address)
                    idle_reader, idle_writer = await asyncio.open_unix_connection(address)
                try:
                    client = HostClient(reader, writer, 10)
                    idle = HostClient(idle_reader, idle_writer, 10)
                    await client.negotiate()
                    await idle.negotiate()
                    writer.write(b'{"v":1,"id":"first","method":"session.list","params":{}}\n'
                                 b'{"v":1,"id":"next","method":"swarm.list","params":{}}\n')
                    await writer.drain()
                    async with asyncio.timeout(15):
                        while not (tmp_path / "request-admitted").exists():
                            await asyncio.sleep(0.025)
                        process.terminate()
                        assert await idle_reader.read() == b""
                        release.touch()
                        reply = await reader.readline()
                        assert reply, "Shutdown discarded the admitted request's reply"
                        assert json.loads(reply) == {
                            "v": 1, "id": "first", "result": {"streams": []},
                        }
                        assert await reader.read() == b""
                    assert await asyncio.to_thread(process.wait, 8) == 0
                finally:
                    release.touch(exist_ok=True)
                    for stream in (writer, idle_writer):
                        stream.close()
                        with suppress(OSError):
                            await stream.wait_closed()
        assert not endpoint.exists()
    assert not (tmp_path / "next-request-dispatched").exists()


async def test_workspace_usage_counts_each_local_workload_with_its_own_date_and_limit_coverage(tmp_path, monkeypatch):
    from llmcore.routing.reservations import SpendQuote

    from wairu.repl.usage_stats import usage_rows
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS, save_darwin_attempt
    from wairu.sessions.journal import JournalWriter, default_journal
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "project"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()

    def set_opening_day(stream, day):
        with journal.transaction(write=True) as db:
            db.execute("UPDATE events SET at=? WHERE stream=? AND seq=1", (day + "T00:00:00+00:00", stream))

    async def record(day, directory, tokens, parent=""):
        turn = CodingReceipts(journal, str(directory), parent=parent)
        if parent:
            await turn.open_interactive(llmcore_session_id=parent, display_prompt="Private fixture prompt")
        else:
            await turn.add("turn.opened", "", version=2)
        fields = {"provider": "openrouter", "model": "team/chat-model", "prompt_tokens": tokens, "completion_tokens": 1}
        if not parent:
            fields["reported_cost_usd"] = 0.0
        tool = "read_image" if parent else "generate_image"
        call = {"id": "fixture-tool", "name": tool, "arguments": {"query": "Private fixture tool input"}}
        usage = {"provider": "openrouter", "configured_instance": "media", "model": "team/vision-model",
                 "prompt_tokens": tokens, "completion_tokens": 3, "reported_cost_usd": 0.01} if parent else {
            "provider": "media", "model": "picture", "reported_cost_usd": 0.02,
        }
        await turn.add("attempt.started", "0", step=0)
        await turn.add("attempt.settled", "0", step=0, text="Private fixture answer", calls=[call], model_usage={
            "version": 1, "source": "provider-reported", "fields": fields,
        })
        await turn.add_call("effect.started", 0, call["id"], call_id=call["id"], proof=None)
        await turn.add_call("tool.result", 0, call["id"], executed=True, result={
            "tool_name": tool, "call_id": call["id"], "success": True, "result": "Private fixture tool output",
        }, provider_tool_usage={"version": 1, "calls": [usage]})
        await turn.add("turn.closed", "", response="Private fixture answer")
        set_opening_day(turn.id, day)

    await record("2026-11-24", workspace, 2, parent="owner")
    await record("2026-11-25", workspace, 100, parent="neighbor")
    await record("2026-11-26", workspace, 5)
    await record("2026-11-27", workspace, 1000)
    await record("2026-11-26", tmp_path, 10000)

    for day, directory, tokens in (
        ("2026-11-24", workspace, 50), ("2026-11-25", workspace, 7),
        ("2026-11-26", workspace, 9), ("2026-11-26", tmp_path, 1000), ("2026-11-27", workspace, 1000),
    ):
        batch = JournalWriter(journal, str(directory), "owner", "swarm")
        await batch.record("open", "batch.opened", {"version": 1, "items": ["Private fixture task"]})
        await batch.record("result", "member.result", {"ordinal": 1, "result": {
            "ok": True, "usage": {"input_tokens": tokens, "output_tokens": 2},
        }})
        set_opening_day(batch.id, day)

    ledger = BudgetLedger(journal, str(workspace))
    budget = ledger.create(10_000, 5)
    council = JournalWriter(journal, str(workspace), "owner", "council")
    await council.record("open", "council.opened", {"budget_id": budget})
    set_opening_day(council.id, "2026-11-26")
    quote = SpendQuote("openrouter", "team/chat-model", "price", 10, 5, 2, 3, "relay")
    owner = f"council/{council.id}/round/1/seat/reader"
    ledger.reserve(budget, owner, "reader", quote, dispatch=True)
    ledger.finish(budget, owner, "reader", {"prompt_tokens": 5, "completion_tokens": 3}, quote.model)
    ledger.reserve(budget, "unrelated", "other", quote, dispatch=True)
    ledger.finish(budget, "unrelated", "other", {"prompt_tokens": 5, "completion_tokens": 3}, quote.model)

    darwin = JournalWriter(journal, str(workspace), "owner", DARWIN_ATTEMPTS)
    await save_darwin_attempt(darwin, 1, {"provider": "openrouter", "model": "team/chat-model", "outcome": "interrupted"})
    await save_darwin_attempt(darwin, 2, {
        "provider": "openrouter", "model": "team/chat-model", "outcome": "completed",
        "prompt_tokens": 11, "completion_tokens": 7, "cost": 0.0004,
    })
    set_opening_day(darwin.id, "2026-11-26")

    filters = ["--since", "2026-11-24", "--before", "2026-11-27", "--limit", "2"]
    result = json.loads(await asyncio.to_thread(
        subprocess.check_output,
        [sys.executable, "-c", "from wairu.cli.main import main; main()", "session", "usage", "--workspace", *filters],
        timeout=25,
    ))
    assert result["schema"] == "wairu.workspace.usage.v1"
    assert result["matching_turns"] == 3
    assert result["turns"] == 2
    assert result["verified_turn_kinds"] == {"interactive": 1, "headless": 1}
    assert result["model_requests"] == {"settled": 2}
    assert result["model_steps"]["input_tokens"] == 105
    assert result["model_steps"]["reported_fees_usd"] == 0.0
    assert result["model_steps"]["fee_coverage"] == 1
    assert result["routes"][0]["model"] == "team/chat-model"
    tools = result["provider_tools"]
    assert (tools["calls"], tools["complete_calls"], tools["input_tokens"], tools["output_tokens"]) == (2, 1, 100, 3)
    assert (tools["input_coverage"], tools["output_coverage"], tools["fee_coverage"]) == (1, 1, 2)
    assert tools["reported_fees_usd"] == 0.03
    [image, vision] = tools["routes"]
    assert (image["tool"], image["output_tokens"], image["output_coverage"]) == ("generate_image", None, 0)
    assert (vision["tool"], vision["instance"], vision["input_tokens"]) == ("read_image", "media", 100)
    swarms, councils, darwin_usage = (result["workloads"][key] for key in ("swarms", "councils", "darwin"))
    assert (swarms["inspected"], swarms["matching"], swarms["input_tokens"]) == (2, 3, 16)
    assert swarms["assignments"] == {"completed": 2}
    assert councils["spending"]["settled"] == 19
    assert councils["spending_unit"] == "nanoUSD"
    assert councils["routes"][0]["instance"] == "relay"
    assert (darwin_usage["usage_entries"], darwin_usage["usage_samples"], darwin_usage["input_tokens"]) == (2, 1, 11)
    assert darwin_usage["estimated_cost_usd"] == 0.0004
    assert darwin_usage["spending"] is None
    assert "Private fixture" not in json.dumps(result)

    rows = dict(await usage_rows(None, "workspace " + " ".join(filters)))
    assert "2 newest of 3 matching" in rows["Turn coverage"]
    assert "exclusive end" in rows["Journaled workspace"]
    assert "16 in / 4 out" in rows["Workspace swarms"]
    assert "settled" in rows["Workspace councils spending · USD"]
    assert "1/2 priced" in rows["Workspace Darwin estimate"]
    assert rows["Workspace provider tool tokens"] == "100 in / 3 out · 1/2 complete"
    assert rows["Workspace provider tool fees"] == "$0.030000 USD · 2/2 reported"
    session = SimpleNamespace(get_session_info=lambda: {"session_id": "neighbor"})
    recorded = dict(await usage_rows(session, "recorded"))
    assert recorded["Journaled provider tools"] == "read_image 1"
    assert recorded["Journaled provider tool tokens"] == "100 in / 3 out · 1/1 complete"
    with pytest.raises(ValueError, match="must precede"):
        await usage_rows(None, "workspace --since 2026-11-27 --before 2026-11-26")


async def test_read_only_socket_usage_and_attempts_match_the_local_journal(tmp_path, monkeypatch):
    from wairu.host.protocol import (
        TURN_CONTEXT_CHANGE,
        TURN_PROVIDER_BUDGET_ADMISSION,
        TURN_PROVIDER_CLIENT_TIMING,
        TURN_PROVIDER_PHASES,
        TURN_PROVIDER_STREAM_DRAIN,
        TURN_RECEIPT_TIMING,
    )
    from wairu.repl.usage_stats import format_attached_conversation_usage
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.recorded_provider import _record

    workspace, home, observer_home = (tmp_path / name for name in ("project", "owner-home", "observer-home"))
    for folder in (workspace, home, observer_home):
        folder.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    phases = [
        {"phase": "resolved", "elapsed_ns": 0}, {"phase": "adapter_entered", "elapsed_ns": 500_000},
        {"phase": "stream_opened", "elapsed_ns": 1_500_000}, {"phase": "stream_consumed", "elapsed_ns": 2_500_000},
        {"phase": "sdk_entered", "elapsed_ns": 4_500_000},
        {"phase": "finished", "elapsed_ns": 42_000_000},
    ]
    queue_timing = {"queue_wait": {"state": "admitted", "queued_ns": 600_000, "end_ns": 900_000}}
    drain_timing = {"at_ns": 10_000_000, "finish_ns": 42_500_000}
    budget_timing = {"state": "admitted", "elapsed_ns": 1_500_000}

    async def close_turn(parent, input_tokens, *, directory=workspace, retry=False, provider_tool=False):
        turn = CodingReceipts(journal, str(directory), parent=parent)
        await turn.open_interactive(llmcore_session_id=parent, display_prompt="Private fixture prompt")
        await turn.add("attempt.started", "0", step=0)
        if retry:
            await turn.add("attempt.not_sent", "0", step=0, required_input_tokens=100, available_input_tokens=80)
            await turn.add("attempt.started", "0/1", step=0)
        calls = [{"id": "fixture-read", "name": "read_file_lines", "arguments": {"path": "Private fixture path"}}] if retry else []
        if provider_tool:
            calls.append({"id": "fixture-search", "name": "web_search", "arguments": {"query": "Private fixture query"}})
        await turn.add("attempt.settled", "0", step=0, text="Private fixture answer", calls=calls, model_usage={
            "version": 1, "source": "provider-reported", "fields": {
                "provider": "openrouter", "configured_instance": "research", "model": "team/chat-model",
                "prompt_tokens": input_tokens, "completion_tokens": 3, "cached_tokens": 2,
                "reported_cost_usd": 0.0,
            },
        })
        if retry:
            await turn.add_call("effect.started", 0, "fixture-read", call_id="fixture-read", proof=None)
            await turn.add_call("tool.result", 0, "fixture-read", executed=True, result={
                "tool_name": "read_file_lines", "call_id": "fixture-read", "success": True,
                "result": {"lines": ["Private fixture content"]},
            })
            _record(journal, str(directory), turn.id, 4, {
                "step": 0, "attempt_sequence": 4, "observed_routes": 2, "routes": [
                    {"instance": "primary", "model": "team/chat-model", "outcome": "failed", "status_code": 429},
                    {"instance": "research", "model": "team/chat-model", "outcome": "returned", "status_code": 200,
                     "duration_ns": 42_000_000, "phases": phases, "prepared_context": {"messages": 4},
                     "dispatch_timing": {"resolved_ns": 500_000, "adapter_entered_ns": 1_000_000},
                     "client_timing": queue_timing, "stream_drain": drain_timing, "budget_admission": budget_timing},
                ],
            })
        if provider_tool:
            await turn.add_call("effect.started", 0, "fixture-search", call_id="fixture-search", proof=None)
            await turn.add_call("tool.result", 0, "fixture-search", executed=True, result={
                "tool_name": "web_search", "call_id": "fixture-search", "success": True,
                "result": "Private fixture search result",
            }, provider_tool_usage={"version": 1, "calls": [{
                "provider": "openrouter", "configured_instance": "search", "model": "team/search-model",
                "prompt_tokens": input_tokens, "reported_cost_usd": 0.0,
            }]})
        await turn.add("turn.closed", "", response="Private fixture answer")
        return turn.id

    anchor = await close_turn("owner", 12, retry=True)
    neighbor = await close_turn("neighbor", 10000, provider_tool=True)
    outside = await close_turn("owner", 10000, directory=tmp_path)
    with journal.transaction(write=True) as db:
        db.executemany("UPDATE events SET at=? WHERE stream=? AND seq=?", [
            (f"2026-11-26T12:00:{stamp}+00:00", anchor, sequence)
            for sequence, stamp in [(2, "01"), (3, "00"), (4, "02"), (5, "02.125"), (6, "03"), (7, "03.025")]
        ])

    def read_cli(*args, user_home):
        return json.loads(subprocess.check_output(
            [sys.executable, "-c", "from wairu.cli.main import main; main()", *args],
            cwd=workspace, env={**os.environ, "HOME": str(user_home)}, timeout=25,
        ))

    with TemporaryDirectory(prefix="wairu-usage-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as client:
                first = await client.read_conversation_usage(anchor)
                assert first["model_steps"]["input_tokens"] == 12
                assert "provider_tools" not in first
                with pytest.raises(HostError, match="Unknown recorded interactive turn"):
                    await client.read_conversation_usage(outside)
                with pytest.raises(HostError, match="unexpected parameter"):
                    await client.call("conversation.usage", anchor_turn_id=anchor, parent="neighbor")
                await close_turn("owner", 8, provider_tool=True)
                current = await client.read_conversation_usage(anchor)
                assert current["turns"] == 2
                assert current["model_steps"]["input_tokens"] == 20
                assert current["model_steps"]["reported_fees_usd"] == 0.0
                assert current["routes"][0]["model"] == "team/chat-model"
                tools = current["provider_tools"]
                assert tools["calls"] == tools["input_coverage"] == tools["fee_coverage"] == 1
                assert tools["input_tokens"] == 8 and tools["output_tokens"] is None
                assert tools["output_coverage"] == 0 and tools["reported_fees_usd"] == 0.0
                assert tools["routes"][0]["tool"] == "web_search" and tools["routes"][0]["instance"] == "search"
                attached = format_attached_conversation_usage(current)
                assert "Provider tools · Calls 1 · Complete token samples 0" in attached
                assert "Output tokens · Unavailable · 0/1 observed" in attached
                assert "web_search · search:team/search-model · 8 in / Unavailable out" in attached
                assert "Private fixture" not in json.dumps(current)
                local, remote = await asyncio.gather(
                    asyncio.to_thread(read_cli, "session", "usage", "owner", user_home=home),
                    asyncio.to_thread(read_cli, "session", "usage", anchor, "--socket", str(endpoint), user_home=observer_home),
                )
                assert current == local == remote
                for turn, scope in ((outside, {}), (neighbor, {"anchor_turn_id": anchor})):
                    with pytest.raises(HostError) as issue:
                        await client.read_turn_attempts(turn, **scope)
                    assert issue.value.error["code"] == "not_found"
                latest = await client.read_turn_attempts(anchor, anchor_turn_id=anchor, limit=1)
                [returned] = latest["requests"]
                assert returned["state"] == "settled" and latest["next_before"] == 4
                assert returned["receipt_elapsed_us"] == 125_000
                assert [r["status_code"] for r in returned["provider_outcome"]["routes"]] == [429, 200]
                assert returned["provider_outcome"]["routes"][-1]["phases"] == phases
                assert returned["provider_outcome"]["routes"][-1]["client_timing"] == queue_timing
                assert returned["provider_outcome"]["routes"][-1]["stream_drain"] == drain_timing
                assert returned["provider_outcome"]["routes"][-1]["budget_admission"] == budget_timing
                assert returned["context_change"] == {"from_request": 2, "state": "unavailable"}
                older = await client.read_turn_attempts(anchor, limit=1, before=latest["next_before"])
                [unsent] = older["requests"]
                assert unsent["state"] == "not sent" and older["next_before"] is None
                assert "provider_outcome" not in unsent and "receipt_elapsed_us" not in unsent
                assert "Private fixture" not in json.dumps(latest)
                tools = await client.turn_tools(anchor, attempt=4)
                assert tools["provider_outcome"] == returned["provider_outcome"]
                [call] = tools["tool_execution"]["calls"]
                assert call["effect_to_result_us"] == 25_000 and "approval_wait_us" not in call
                cli = await asyncio.to_thread(read_cli, "turn", "attempts", anchor, "--json", "--limit", "1",
                                              "--socket", str(endpoint), user_home=observer_home)
                assert cli == latest
                client.hello["capabilities"].remove(TURN_PROVIDER_BUDGET_ADMISSION)
                legacy_budget = await client.read_turn_attempts(anchor, limit=1)
                legacy_route = legacy_budget["requests"][0]["provider_outcome"]["routes"][-1]
                assert "budget_admission" not in legacy_route and legacy_route["client_timing"] == queue_timing
                legacy_tools = await client.turn_tools(anchor, attempt=4)
                assert legacy_tools["provider_outcome"]["routes"][-1] == legacy_route
                client.hello["capabilities"].remove(TURN_PROVIDER_STREAM_DRAIN)
                legacy_drain = await client.read_turn_attempts(anchor, limit=1)
                legacy_route = legacy_drain["requests"][0]["provider_outcome"]["routes"][-1]
                assert "stream_drain" not in legacy_route and legacy_route["client_timing"] == queue_timing
                legacy_tools = await client.turn_tools(anchor, attempt=4)
                assert legacy_tools["provider_outcome"]["routes"][-1] == legacy_route
                client.hello["capabilities"].remove(TURN_PROVIDER_CLIENT_TIMING)
                legacy_timing = await client.read_turn_attempts(anchor, limit=1)
                legacy_route = legacy_timing["requests"][0]["provider_outcome"]["routes"][-1]
                assert "client_timing" not in legacy_route and legacy_route["phases"] == phases
                legacy_tools = await client.turn_tools(anchor, attempt=4)
                assert legacy_tools["provider_outcome"]["routes"][-1] == legacy_route
                client.hello["capabilities"].remove(TURN_RECEIPT_TIMING)
                client.hello["capabilities"].remove(TURN_PROVIDER_PHASES)
                client.hello["capabilities"].remove(TURN_CONTEXT_CHANGE)
                legacy = await client.read_turn_attempts(anchor, limit=1)
                assert {"receipt_elapsed_us", "context_change"}.isdisjoint(legacy["requests"][0])
                legacy_tools = await client.turn_tools(anchor, attempt=4)
                assert legacy_tools["provider_outcome"] == legacy["requests"][0]["provider_outcome"]
                assert all("phases" not in row for row in legacy_tools["provider_outcome"]["routes"])
                [legacy_call] = legacy_tools["tool_execution"]["calls"]
                assert "effect_to_result_us" not in legacy_call

            if find_spec("avui") is not None:
                from avui.backend import HeadlessBackend, HeadlessConfig
                from avui.core import Size
                from avui.runtime import EventEmitter, VirtualClock

                from wairu.tui.turn_observer import TurnObserver

                monkeypatch.setenv("HOME", str(observer_home))
                backend = HeadlessBackend(HeadlessConfig(Size(105, 24)))
                observer = TurnObserver(endpoint, str(workspace), anchor, conversation=True, backend=backend)
                run = asyncio.create_task(observer.run())
                emitter = EventEmitter(lambda: 1, VirtualClock(), "attached-attempts-test")

                async def until(check):
                    async with asyncio.timeout(8):
                        while not check():
                            await asyncio.sleep(0.01)

                def keypress(key):
                    backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

                try:
                    await until(lambda: observer.client is not None and observer.composer.tree is not None)
                    observer.composer.set_text("/usage")
                    assert observer.composer.submit()
                    await until(lambda: "Journaled conversation usage" in backend.plain_text())
                    text = backend.plain_text()
                    assert "2/2 turns verified" in text and "Input tokens · 20" in text
                    assert "Cache read tokens · 4" in text
                    assert "Provider-reported fees · $0.000000 USD" in text
                    observer.composer.set_text("/status attempts --limit 1")
                    assert observer.composer.submit()
                    await until(lambda: "HTTP 429" in backend.plain_text())
                    assert "HTTP 200" in backend.plain_text() and "125.0 ms to receipt" in backend.plain_text()
                    assert "vs request #2" in backend.plain_text()
                    keypress("Enter")
                    await until(lambda: "read_file_lines · succeeded" in backend.plain_text())
                    tool_view = backend.plain_text()
                    assert "Tools · request #4" in tool_view and "effect start #6 · result #7" in tool_view
                    assert "effect to result 25.0 ms" in tool_view
                    assert "Private fixture" not in tool_view
                    keypress("Esc")
                    await until(lambda: "Provider request history" in backend.plain_text())
                    keypress("]")
                    await until(lambda: "not sent · receipt #3" in backend.plain_text())
                    keypress("[")
                    await until(lambda: "HTTP 429" in backend.plain_text())
                    keypress("Esc")
                    await until(lambda: observer.attempt_view is None and observer.composer.tree.focused_widget is observer.composer)
                    observer.composer.set_text("/status attempts --limit 2")
                    assert observer.composer.submit()
                    await until(lambda: observer.attempt_view is not None and "Request #2 · step 1" in backend.plain_text())
                    assert observer.attempt_view.tree.focused_widget is observer.attempt_view.selection
                    keypress("Down")
                    await until(lambda: "not sent · receipt #3" in backend.plain_text())
                    keypress("Enter")
                    await until(lambda: "Tools · request #2" in backend.plain_text())
                    assert "Attempt outcome · not sent" in backend.plain_text()
                finally:
                    observer.app.stop(reason="test complete")
                    await run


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


async def test_read_only_host_opens_exact_worker_tool_output(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CODING_RECEIPT_VERSION
    from wairu.sessions.swarm_streams import RecordedWorker

    workspace, home, reader_home = (tmp_path / name for name in ("project", "home", "reader"))
    workspace.mkdir()
    reader_home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    secret = "sk-fixture_key_must_not_appear"

    async def seed(root, results):
        batch = SwarmReceipts(journal, str(root), "owner")
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": "owner", "description": "Review fixtures",
            "items": [f"Member assignment {ordinal}" for ordinal in range(1, len(results) + 1)],
        })
        for ordinal, label in enumerate(results, 1):
            await batch.member_event(ordinal, None, stream_origin=1)
            worker = RecordedWorker(journal, str(root), "owner", batch.id, ordinal, 1, 1, None, None)
            turn = worker.turn(0)
            await turn.record("open", "turn.opened", {
                "version": CODING_RECEIPT_VERSION, "worker": worker.turn_identity(0, None),
                "llmcore_session_id": worker.session, "prompt": "Private worker prompt", "rounds": 3, "send_system": True,
            })
            await turn.record("proposal", "attempt.settled", {"step": 0, "calls": [{
                "id": "shared-wire-id", "name": "read_file_lines", "arguments": {"path": "private-argument.txt"},
            }], "worker_usage": dict.fromkeys(turn._USAGE_FIELDS)})
            await turn.record("result", "tool.result", {
                "step": 0, "executed": True, "pending": None,
                "result": {"tool_name": "read_file_lines", "call_id": "shared-wire-id", "success": True,
                           "result": {"api_key": secret, "text": label + " " + "x " * 2000 + "Last page for " + label}},
            })
        return batch

    batch = await seed(workspace, ("First worker output", "Second worker output"))
    foreign = await seed(workspace, ("Other batch output",))
    launcher = Path(sys.executable).with_name("wairu")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as process:
            async with ready_socket(process, endpoint, workspace, request_timeout=10) as client:
                timeline = await client.read_swarm_timeline(batch.id)
                left, right = [row for row in timeline["worker_events"] if row["kind"] == "tool.result"]
                seq = right["sequence"]
                assert left["sequence"] == seq and left["turn_id"] != right["turn_id"]
                assert "Second worker output" not in json.dumps(timeline)
                report = await client.read_swarm_tool_receipt(batch.id, right["turn_id"], seq)
                assert report["worker"] == {"batch": batch.id, "member": 2, "origin": 1, "iteration": 0}
                assert report["state"] == "succeeded" and "output" not in report
                first = await client.read_swarm_tool_receipt(batch.id, right["turn_id"], seq, output=True)
                page = first["output"]
                assert page["next_offset"] == 4000
                assert "Second worker output" in page["text"] and "[REDACTED]" in page["text"]
                assert all(value not in page["text"] for value in (secret, "First worker output", "private-argument.txt"))
                after = await client.read_swarm_tool_receipt(batch.id, right["turn_id"], seq, output=True,
                                                             offset=page["next_offset"], expected=first)
                assert "Last page for Second worker output" in after["output"]["text"]
                with pytest.raises(HostConnectionError, match="differs from the original"):
                    await client.read_swarm_tool_receipt(batch.id, left["turn_id"], seq, output=True, expected=first)
                with pytest.raises(HostError, match="No matching recorded worker turn"):
                    await client.read_swarm_tool_receipt(foreign.id, right["turn_id"], seq, output=True)
                with pytest.raises(HostError, match="not a tool result"):
                    await client.read_swarm_tool_receipt(batch.id, right["turn_id"], 1)
                view = await client.read_swarm_timeline(batch.id, member=2)
                index = len(view["batch_events"]) + view["worker_events"].index(right)

                def drive():
                    env = {**os.environ, "HOME": str(reader_home), "TERM": "xterm-256color"}
                    command = [str(launcher), "swarm", "receipt", batch.id, right["turn_id"], str(seq), "--output", "--json"]
                    remote = subprocess.run([*command, "--socket", str(endpoint)], cwd=workspace, env=env,
                                            capture_output=True, text=True, timeout=16)
                    assert remote.returncode == 0, remote.stderr
                    assert json.loads(remote.stdout) == first
                    local = subprocess.run(command, cwd=workspace, env={**env, "HOME": str(home)},
                                           capture_output=True, text=True, timeout=16)
                    assert local.returncode == 0 and json.loads(local.stdout) == first, local.stderr
                    log = tmp_path / "worker-receipt-pty.log"
                    with Peer([str(launcher), "swarm", "attach", batch.id, "--socket", str(endpoint)], env, workspace, 35, log) as peer:
                        peer.terminal(b"/timeline")
                        peer.send(b"\t/timeline 2\r")
                        peer.terminal(b"Roster admitted")
                        peer.send(b"\x1b[B" * index + b"\r")
                        peer.terminal(b"F5 Tool output")
                        peer.send(b"\x1b[15~")
                        peer.terminal(b"Second worker output")
                        peer.send(b"\x1b[15~")
                        peer.terminal(b"Last page for Second worker output")
                        peer.send(b"\x1b[17~")
                        peer.terminal(b"Second worker output")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    assert secret.encode() not in log.read_bytes()

                await asyncio.to_thread(drive)
    assert not (reader_home / ".local/share/wairu/journal").exists()


async def test_read_only_swarm_terminal_copies_exact_council_drafts(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.subagents import SubagentResult

    workspace, home, observer_home = (tmp_path / name for name in ("project", "home", "observer"))
    workspace.mkdir()
    observer_home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    batch = SwarmReceipts(journal, str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review changes", "items": ["API", "CLI", "UI"],
    })
    await batch.member_event(1, SubagentResult(ok=True, summary="First confirmed finding."))
    first = batch.tail
    await batch.member_event(2, SubagentResult(error="No finding"))
    await batch.member_event(3, SubagentResult(ok=True, summary="Third confirmed finding."))
    third = batch.tail
    await batch.record("close", "batch.closed", {"state": "partial"})

    def clipboard(*reports):
        selectors = " ".join(f"--finding '{batch.id}:{member}@1#{receipt}'" for member, receipt in reports)
        command = f"/council ask {selectors}"
        return b"\x1b]52;c;" + b64encode(command.encode()) + b"\x07"

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as client:
                view = await client.read_swarm_view(batch.id)
                assert view["council_receipts"] == [first, third]
            command = [*COMMAND[:-1], "swarm", "attach", batch.id, "--socket", str(endpoint)]
            env = {key: value for key, value in os.environ.items() if key not in ("DISPLAY", "WAYLAND_DISPLAY")}
            env.update(HOME=str(observer_home), TERM="xterm-256color", PATH="")
            down = b"\x1b[B"
            await asyncio.to_thread(
                run_terminal_case, command, env,
                [
                    (b"v Copy council draft", down + b" " + down * 2 + b" v"),
                    ((clipboard((1, first), (3, third)), b"Terminal copy requested"), b"o"),
                    ((b"Third confirmed finding.", b"v Copy council draft"), b"v"),
                    ((clipboard((3, third)), b"Terminal copy requested"), b"\x11"),
                ],
                cwd=workspace, line_input=False,
            )
    assert not (observer_home / ".local/share/wairu/journal").exists()


async def test_goal_queue_socket_pages_exact_revisions_and_preserves_read_only_scope(tmp_path):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.conversation_goals import ConversationGoal

    workspace, home = tmp_path / "project", tmp_path / "home"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")

    def anchor(root, parent):
        turn = uuid4().hex
        journal.append(stream=turn, workspace=str(root), parent=parent, category="coding", expected_tail=0,
                       command="open", kind="turn.opened", body={"parent_session": parent})
        return turn

    owner, sibling, foreign = anchor(workspace, "owner"), anchor(workspace, "sibling"), anchor(tmp_path, "owner")
    # Escaped control characters make this exceed a single snapshot page.
    payload = "x" + "\x01" * 4094 + "y"
    with TemporaryDirectory(prefix="wairu-goal-view-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint) as process:
            async with ready_socket(process, endpoint, workspace) as client, attach_host(endpoint) as observer:
                empty = await observer.read_goal_queue(owner)
                view = empty
                for number in range(12):
                    view = await client.change_goal_queue(owner, "add", at=view["at"], value=str(number) + payload[:-2])
                assert observer.hello["workspace"] == str(workspace)
                assert view == await observer.read_goal_queue(owner)
                assert view["entries"][-1]["objective"] == "11" + payload[:-2]
                first = view["entries"][0]["id"]
                moved = await client.change_goal_queue(owner, "move", at=view["at"], identifier=first, value="2")
                restored = await client.change_goal_queue(owner, "move", at=moved["at"], identifier=first, value="1")
                assert restored["entries"] == view["entries"]
                with pytest.raises(HostError) as stale:
                    await observer.change_goal_queue(owner, "start", at=view["at"])
                assert stale.value.error["code"] == "conflict"
                queued = await client.change_goal_queue(owner, "start", at=restored["at"])
                assert queued["start_requested"] and queued["goal"] is None
                assert await observer.read_goal_queue(sibling) == {**empty, "anchor_turn_id": sibling}
                with pytest.raises(HostError) as outside:
                    await observer.read_goal_queue(foreign)
                assert outside.value.error["code"] == "not_found"

        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as client:
                assert await client.read_goal_queue(owner) == queued
                assert "goal.queue.change" not in client.hello["capabilities"]
                with pytest.raises(HostError) as forbidden:
                    await client.change_goal_queue(owner, "withdraw", at=queued["at"])
                assert forbidden.value.error["code"] == "forbidden"

                journal.append(stream=owner, workspace=str(workspace), parent="owner", category="coding",
                               expected_tail=1, command="close", kind="turn.closed", body={"response": "Anchor settled."})
                store = ConversationGoal(journal, str(workspace), "owner")
                selection = store.next_queued_round()
                turn = CodingReceipts(journal, str(workspace), selection.turn_id, parent="owner")
                await turn.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id="owner")
                exposed = (await client.read_goal_queue(owner))["goal"]
                assert exposed == store.read() and exposed["waiting_turn"] == turn.id
                assert exposed["last_round"] == {"turn_id": turn.id, "ordinal": 1, "at": turn.tail, "outcome": "open"}
                assert (await client.read_goal_queue(sibling))["goal"] is None


async def test_attached_theme_picker_saves_and_reopens_the_explicit_profile(tmp_path, monkeypatch):
    from wairu.repl.appearance import profile_theme

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace, home = tmp_path / "workspace", tmp_path / "home"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    turn = uuid4().hex
    journal.append(stream=turn, workspace=str(workspace), parent="owner", category="coding", expected_tail=0,
                   command="open", kind="turn.opened", body={"parent_session": "owner", "display_prompt": "Recorded prompt."})
    profile = tmp_path / "selected.toml"
    profile.write_text('[wairu.interactive]\ntheme = "terminal" # owner preference\n')
    launcher = str(Path(sys.executable).with_name("wairu"))
    with TemporaryDirectory(prefix="wairu-theme-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(launcher, "host")) as process:
            async with ready_socket(process, endpoint, workspace):
                def drive():
                    argv = [launcher, "--config", str(profile), "turn", "attach", turn, "--socket", str(endpoint)]
                    env = {**os.environ, "TERM": "xterm-256color", "COLORTERM": "truecolor", "HOME": str(home)}
                    with Peer(argv, env, workspace, 25, tmp_path / "theme-selection.log") as terminal:
                        terminal.terminal(b"Shared host connected")
                        terminal.send(b"/theme\r")
                        terminal.terminal(b"Terminal theme")
                        terminal.send(b"\x1b[F")
                        terminal.send(b"s")
                        terminal.terminal(b"Theme high-contrast")
                        terminal.send(b"/quit\r")
                        assert terminal.process.wait(timeout=8) == 0
                    assert profile_theme(profile) == "high-contrast"
                    with Peer(argv, env, workspace, 25, tmp_path / "theme-reopened.log") as terminal:
                        terminal.terminal(b"Shared host connected")
                        terminal.send(b"/theme status\r")
                        terminal.terminal(b"profile high-contrast")
                        terminal.send(b"/theme auto\r")
                        terminal.terminal(b"Theme terminal")
                        terminal.send(b"/quit\r")
                        assert terminal.process.wait(timeout=8) == 0
                    assert profile_theme(profile) == "high-contrast"

                await asyncio.to_thread(drive)
                assert not (home / ".config/wairu/config.toml").exists()


async def test_schedule_controls_survive_lost_reply_and_preserve_claimed_work(tmp_path, monkeypatch):
    import time

    from tests.unit.test_workflows import plan, step
    from wairu.sessions.schedule_rules import ScheduleRule
    from wairu.sessions.workflow_notifications import enroll_webhook
    from wairu.sessions.workflow_plan import PATCH
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows, WorkflowTools

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace, home, foreign = (tmp_path / name for name in ("project", "home", "foreign"))
    workspace.mkdir()
    foreign.mkdir()
    note = workspace / "source.txt"
    note.write_text("pending\n")
    journal = SessionJournal(home / ".local/share/wairu/journal")
    schedules = WorkflowSchedules(Workflows(journal, workspace))
    tools = await WorkflowTools.load(workspace, {})
    definition = plan(tools, [step("edit", PATCH, {"path": "source.txt", "old_string": "pending", "new_string": "done"})])
    now = int(time.time())
    timing = ScheduleRule(anchor_utc=now - 1, interval_seconds=600)
    monkeypatch.setenv("WAIRU_TEST_PRIVATE_WEBHOOK", "http://127.0.0.1:1/private-destination")
    first = schedules.create(definition, timing, 300, webhook=enroll_webhook("WAIRU_TEST_PRIVATE_WEBHOOK"))
    second = schedules.create(definition, timing, 300)
    outside = WorkflowSchedules(Workflows(journal, foreign)).create(definition, timing, 300)
    schedules.deliver(now)
    pending = schedules.show(first["id"])["last_run"]
    claimed_id = schedules.show(second["id"])["last_run"]
    active = await schedules.workflows.run(claimed_id, tools, worker_cursor=1)
    assert active["claimed"] and active["state"] == "awaiting_approval"
    anchor = uuid4().hex
    journal.append(stream=anchor, workspace=str(workspace), parent="owner", category="coding",
                   expected_tail=0, command="open", kind="turn.opened", body={"parent_session": "owner"})

    launcher = str(Path(sys.executable).with_name("wairu"))
    reviewed = {"kind": "workflow", "schedule": first["id"]}
    command = uuid4().hex
    pause = {**reviewed, "revision": 1, "action": "pause", "command_id": command}
    dropped = """
import json
import os
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

reply = HostConnection.reply
def drop(self, frame):
    result = reply(self, frame)
    if json.loads(frame)['method'] == 'schedule.change' and 'result' in json.loads(result):
        os._exit(97)
    return result
HostConnection.reply = drop
main()
"""
    with TemporaryDirectory(prefix="wairu-sched-") as scratch:
        endpoint = Path(scratch) / "companion.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(launcher, "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                visible = await client.schedule_view("list")
                assert {row["id"] for row in visible["schedules"]} == {first["id"], second["id"]}
                before = await client.schedule_view("show", **reviewed)
                assert before["last_occurrence"]["id"] == pending and not before["last_occurrence"]["claimed"]
                assert before["notifications"]["enabled"]
                receipts = await client.schedule_view("notifications", schedule=first["id"])
                assert receipts["notifications"][0]["state"] == "pending"
                history = await client.schedule_view("history", **reviewed)
                shared = json.dumps([before, receipts, history])
                for private in ("WAIRU_TEST_PRIVATE_WEBHOOK", first["webhook"]["destination"], "private-destination", "old_string", "owner_uid"):
                    assert private not in shared
                with pytest.raises(HostError) as denied:
                    await client.schedule_view("change", **pause)
                assert denied.value.error["code"] == "forbidden"
                with pytest.raises(HostError) as missing:
                    await client.schedule_view("show", kind="workflow", schedule=outside["id"])
                assert missing.value.error["code"] == "not_found"

        with local_host(workspace, home, endpoint, command=(sys.executable, "-c", dropped, "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                with pytest.raises(HostConnectionError):
                    await client.schedule_view("change", **pause)
            assert await asyncio.to_thread(process.wait, 8) == 97
        assert schedules.workflows.show(pending)["state"] == "cancelled"
        assert schedules.workflows.show(claimed_id) == active

        with local_host(workspace, home, endpoint, command=(launcher, "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                recovered = await client.schedule_view("change", **pause)
                assert recovered["command_id"] == command and recovered["schedule"]["revision"] == 2
                assert recovered["schedule"]["through_seq"] == before["through_seq"] + 1
                fenced = await client.schedule_view("show", **reviewed)
                assert fenced["last_occurrence"]["receipt"] == "workflow.cancelled"
                for change in ({"action": "resume"}, {"command_id": uuid4().hex}):
                    with pytest.raises(HostError) as conflict:
                        await client.schedule_view("change", **{**pause, **change})
                    assert conflict.value.error["code"] == "conflict"

                def drive_terminal():
                    args = [launcher, "turn", "attach", anchor, "--socket", str(endpoint)]
                    env = {**os.environ, "HOME": str(home), "TERM": "xterm-256color"}
                    with Peer(args, env, workspace, 35, tmp_path / "schedule-attach.log") as peer:
                        peer.terminal(b"Shared host connected")
                        peer.send(b"/schedule list\r")
                        peer.terminal(b"Workspace schedules")
                        peer.send(f"/schedule show workflow {second['id']}\r".encode())
                        peer.terminal(b"workflow.yielded")
                        peer.send(f"/schedule pause workflow {second['id']} 1\r".encode())
                        peer.terminal(b"paused")
                        peer.send(f"/schedule edit workflow {first['id']} 2 --at 2050-01-01T00:00:00Z\r".encode())
                        peer.terminal(b"revision 3")
                        peer.send(f"/schedule resume workflow {first['id']} 3\r".encode())
                        peer.terminal(b"2050-01-01T00:00:00Z")
                        peer.send(b"/quit\r")
                        assert peer.process.wait(timeout=8) == 0

                await asyncio.to_thread(drive_terminal)
                claimed = await client.schedule_view("show", kind="workflow", schedule=second["id"])
                assert claimed["state"] == "paused" and claimed["last_occurrence"]["claimed"]
                assert claimed["last_occurrence"]["through_seq"] == active["through_seq"]
                retimed = await client.schedule_view("show", **reviewed)
                assert retimed["revision"] == 4 and retimed["state"] == "active"
                assert retimed["next_occurrences"] == ["2050-01-01T00:00:00Z"]
                assert retimed["target"] == before["target"] and retimed["notifications"] == before["notifications"]
                assert await client.schedule_view("change", **pause) == recovered
                prefix = await client.schedule_view("history", **reviewed, through=before["through_seq"])
                assert prefix == history

    await schedules.workflows.decide(claimed_id, active["steps"]["edit"]["approval"], True)
    ((run, cursor),) = schedules.due(int(time.time()))
    assert run == claimed_id
    result = await schedules.workflows.run(run, tools, worker_cursor=cursor)
    assert result["state"] == "completed" and note.read_text() == "done\n"


async def test_attachment_pages_older_history_without_replaying_live_controls(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace, home, observer_home = (tmp_path / name for name in ("project", "home", "observer"))
    workspace.mkdir()
    observer_home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    anchor, active, foreign = (uuid4().hex for _ in range(3))
    request, decided, settled = ("a" * 64, "b" * 64, "c" * 64)
    secret = "private approval argument marker"

    def add(turn, seq, kind, body, *, key=None):
        journal.append(stream=turn, workspace=str(workspace if turn != foreign else tmp_path), category="coding",
                       parent="owner", expected_tail=seq - 1, command=f"{kind}/{seq if key is None else key}",
                       kind=kind, body=body)

    add(anchor, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "First historical prompt."})
    add(anchor, 2, "turn.closed", {"response": "First historical answer."})
    add(foreign, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "Foreign history."})
    add(active, 1, "turn.opened", {"parent_session": "owner", "display_prompt": "Open turn prompt."})
    for seq, step, identifier in ((2, 0, request), (3, 1, decided), (4, 2, settled)):
        add(active, seq, "approval.requested", {"tool": "run_command", "request_id": identifier,
                                               "call_id": "reused", "step": step, "diff": secret}, key=f"{step}/reused")
    add(active, 5, "approval.decided", {"request_id": decided, "call_id": "reused", "step": 1, "approved": False},
        key="1/reused")
    add(active, 6, "tool.result", {"step": 2, "result": {"call_id": "reused", "tool_name": "run_command",
                                                        "success": True, "result": {"returncode": 0}}}, key="2/reused")
    for seq in range(7, 219):
        add(active, seq, "test.display_omitted", {})
    add(active, 219, "tool.result", {"step": 3, "result": {"call_id": "different", "tool_name": "recent_marker",
                                                          "success": True}}, key="3/different")

    launcher = Path(sys.executable).with_name("wairu")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                exact = await client.transcript_window(active)
                window = await client.transcript_window(anchor, conversation=True)
                assert (exact["after"], exact["through"], window["after"], window["through"]) == (119, 219, 121, 221)
                [exact_approval] = exact["pending_approvals"]
                [approval] = window["pending_approvals"]
                assert exact_approval["request_id"] == request and exact_approval["seq"] == 2
                assert approval == {**exact_approval, "turn_id": active, "position": 4}
                assert secret not in json.dumps(window)
                for selected, conversation in ((foreign, True), (foreign, False)):
                    with pytest.raises(HostError) as error:
                        await client.transcript_window(selected, conversation=conversation)
                    assert error.value.error["code"] == "not_found"
                with pytest.raises(HostError) as error:
                    await client.transcript_window(anchor, conversation=True, limit=101)
                assert error.value.error["code"] == "invalid_params"

                def drive():
                    log = tmp_path / "transcript-pty.log"
                    cli = [str(launcher), "turn", "attach", anchor, "--socket", str(endpoint), "--conversation"]
                    env = {**os.environ, "HOME": str(observer_home), "TERM": "xterm-256color"}
                    with Peer(cli, env, workspace, 25, log) as peer:
                        peer.terminal(b"Shared host connected")
                        output = log.read_bytes()
                        assert b"First historical prompt." not in output
                        assert b"recent_marker" in output and b"Alt+R or /review 4" in output
                        peer.send(b"/history\r")
                        peer.terminal(b"positions 122")
                        peer.send(b"]")
                        peer.terminal("22–121".encode())
                        peer.send(b"]")
                        peer.terminal(b"First historical prompt.")
                        add(active, 220, "approval.decided", {"request_id": request, "call_id": "reused", "step": 0,
                                                               "approved": False}, key="0/reused")
                        add(active, 221, "turn.closed", {"response": "New live answer."})
                        peer.send(b"[")
                        peer.terminal("22–121".encode())
                        peer.send(b"\x1b")
                        peer.terminal(b"Approval 4 denied.")
                        peer.terminal(b"New live answer.")
                        peer.send(b"/review 4\r")
                        peer.terminal(b"a pending approval")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    assert secret.encode() not in log.read_bytes()

                await asyncio.to_thread(drive)
                pages = [page async for page in client.conversation_pages(
                    anchor, after_position=window["after"], through_position=window["through"], limit=20,
                )]
                assert len(pages) == 5 and all(page["through_position"] == 221 for page in pages)
                assert [row["tool"] for page in pages for row in page["records"]] == ["recent_marker"]
                final = await client.transcript_window(anchor, conversation=True)
                assert final["through"] == 223 and final["pending_approvals"] == []
    assert not (observer_home / ".local/share/wairu/journal").exists()


async def test_companion_reads_structured_output_across_verified_pages(tmp_path, monkeypatch):
    from wairu.sessions.response_schema import AnswerCheck, ResponseSchema

    workspace, home = tmp_path / "project", tmp_path / "home"
    workspace.mkdir()
    home.mkdir()
    data_home = home / "data"
    journal = SessionJournal(data_home / "wairu/journal")
    anchor, answer = uuid4().hex, uuid4().hex
    schema = ResponseSchema({"type": "object", "properties": {"details": {"type": "string"}},
                             "required": ["details"]})
    prefix = "x" * (TRANSCRIPT_TEXT_LIMIT - len('{"details":"') - 1)
    value = {"details": prefix + "😀" + "y" * 6000}
    settled = schema.result(AnswerCheck(value=value), False)
    raw = settled["response"].encode("utf-8")
    assert raw[TRANSCRIPT_TEXT_LIMIT - 1:TRANSCRIPT_TEXT_LIMIT + 3] == "😀".encode("utf-8")
    for turn, result in ((anchor, {"response": "Earlier plain answer."}), (answer, settled)):
        for seq, (kind, fields) in enumerate((
            ("turn.opened", {"parent_session": "owner", "display_prompt": "Review."}),
            ("turn.closed", result),
        ), start=1):
            journal.append(stream=turn, workspace=str(workspace), category="coding", parent="owner",
                           expected_tail=seq - 1, command=kind, kind=kind, body=fields)

    launcher = Path(sys.executable).with_name("wairu")
    env = {**os.environ, "HOME": str(home), "XDG_DATA_HOME": str(data_home)}
    async with connect_host(workspace, command=(str(launcher), "host"), env=env, read_only=True) as client:
        expected = {key: settled[key] for key in ("response_validation", "structured_response")}
        assert await client.read_structured_response(answer, 2) == expected
        assert await client.read_structured_response(anchor, 4, conversation=True) == expected
        with pytest.raises(HostConnectionError, match="differs from the expected schema"):
            await client.read_structured_response(answer, 2, expected_schema_sha256="0" * 64)
        for turn, coordinate in ((anchor, 2), (answer, 1)):
            with pytest.raises(HostError, match="No settled structured response"):
                await client.read_structured_response(turn, coordinate)

        # A consistent second fetch can still disagree with the selected record.
        alternate = raw.replace(b"yyy", b"zzz", 1)
        call = client.call

        async def substitute_ranges(method, **params):
            page = await call(method, **params)
            if method == "session.transcript.text":
                data = alternate[params["offset"]:params["offset"] + params["limit"]]
                page.update(base64=b64encode(data).decode(), page_sha256=sha256(data).hexdigest(),
                            text_sha256=sha256(alternate).hexdigest())
            return page

        with monkeypatch.context() as faults:
            faults.setattr(client, "call", substitute_ranges)
            with pytest.raises(HostConnectionError, match="checksum differs from its transcript receipt"):
                await client.read_structured_response(anchor, 4, conversation=True)


async def test_saved_transcript_text_opens_from_history_and_exports_exact_bytes(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.tui.transcript_text import TEXT_PAGE_BYTES, text_page

    workspace, home, observer_home = (tmp_path / name for name in ("project", "home", "observer"))
    workspace.mkdir()
    observer_home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    anchor, later, neighbor = (uuid4().hex for _ in range(3))
    marker = "Visible first prompt.\n"
    prefix = marker + "x" * (TEXT_PAGE_BYTES - len(marker.encode()) - 1)
    prompt = prefix + "😀\nPage two begins.\n" + "y" * 70_000 + "\nLast exact line.\n"
    raw = prompt.encode()
    for glyph in "é€😀":
        crossing = (prefix + glyph + "rest").encode()
        first, start, end = text_page(crossing[:TEXT_PAGE_BYTES + 3], 0)
        second, continuation, last = text_page(crossing[TEXT_PAGE_BYTES:], TEXT_PAGE_BYTES)
        assert first + second == crossing.decode() and (start, end, continuation, last) == (
            0, TEXT_PAGE_BYTES - 1 + len(glyph.encode()), TEXT_PAGE_BYTES - 1 + len(glyph.encode()), len(crossing),
        )

    def add(turn, seq, kind, body, *, parent="owner"):
        journal.append(stream=turn, workspace=str(workspace), category="coding", parent=parent,
                       expected_tail=seq - 1, command=f"{kind}/{seq}", kind=kind, body=body)

    add(anchor, 1, "turn.opened", {"parent_session": "owner", "display_prompt": prompt,
                                  "prompt": "Hidden expanded user input", "system_prompt": "Hidden system prompt"})
    add(anchor, 2, "turn.closed", {"response": "Visible saved answer."})
    add(neighbor, 1, "turn.opened", {"parent_session": "neighbor", "prompt": "Unrelated prompt"}, parent="neighbor")
    add(later, 1, "turn.opened", {"parent_session": "owner", "prompt": "Second user prompt."})
    add(later, 2, "attempt.started", {"step": 0})
    add(later, 3, "attempt.settled", {"step": 0, "stream_finish_reason": "tool_calls", "text": (
        "<thinking>Hidden tool reasoning</thinking>Visible settled tool text."
    ), "calls": [{"arguments": "Hidden tool arguments"}]})
    add(later, 4, "turn.closed", {"response": "Visible later answer.\x1b[31m"})

    launcher = Path(sys.executable).with_name("wairu")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                first, data = await client.transcript_text_range(anchor, 1, conversation=True, limit=3)
                assert data == raw[:3] and first["next_offset"] == 3 and first["seq"] == 1
                assert first["text_bytes"] == len(raw) and first["position"] == 1
                with pytest.raises(HostConnectionError, match="differs from the original"):
                    await client.transcript_text_range(anchor, 1, conversation=True, offset=3,
                                                       expected={**first, "text_sha256": "0" * 64})
                for coordinate in (4, 7):
                    with pytest.raises(HostError, match="No transcript text"):
                        await client.transcript_text_range(anchor, coordinate, conversation=True)
                tool, text = await client.transcript_text_range(anchor, 5, conversation=True)
                assert (tool["turn_id"], tool["seq"], tool["position"]) == (later, 3, 5)
                assert text == b"Visible settled tool text."
                _, answer = await client.transcript_text_range(anchor, 6, conversation=True)
                assert answer == b"Visible later answer.\x1b[31m"
                client.hello["capabilities"].remove("conversation.transcript.text")
                _, legacy_text = await client.transcript_text_range(anchor, 5, conversation=True)
                assert legacy_text == text

                def drive():
                    log = tmp_path / "exact-text-pty.log"
                    cli = [str(launcher), "turn", "attach", anchor, "--socket", str(endpoint), "--conversation"]
                    env = {**os.environ, "HOME": str(observer_home), "TERM": "xterm-256color"}
                    with Peer(cli, env, workspace, 32, log) as peer:
                        peer.terminal(b"Shared host connected")
                        peer.send(b"/history\r")
                        peer.terminal(b"Open text at top")
                        peer.send(b"\r")
                        peer.terminal(b"sequence 1")
                        peer.terminal(b"] Next")
                        peer.send(b"]")
                        peer.terminal(b"Page two begins.")
                        peer.send(b"[")
                        peer.terminal(b"Visible first prompt.")
                        peer.send(b"\x1b")
                        peer.terminal(b"Open text at top")
                        peer.send(b"\x1b")
                        peer.terminal(b"watching conversation")
                        peer.send(b"/text 6\r")
                        peer.terminal(b"position 6")
                        peer.terminal(b"Visible later answer.\\x1b[31m")
                        peer.send(b"\x1b")
                        peer.terminal(b"watching conversation")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    assert b"Hidden " not in log.read_bytes()

                await asyncio.to_thread(drive)

                async def export(user_home, *options):
                    process = await asyncio.create_subprocess_exec(
                        str(launcher), "turn", "text", anchor, "1", *options, cwd=workspace,
                        env={**os.environ, "HOME": str(user_home)}, stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    output, error = await asyncio.wait_for(process.communicate(), timeout=10)
                    assert process.returncode == 0, error.decode(errors="replace")
                    return output

                assert await export(home) == raw
                assert await export(observer_home, "--conversation", "--socket", str(endpoint)) == raw
    assert not (observer_home / ".local/share/wairu/journal").exists()


async def test_attached_tool_receipts_preserve_source_scope_and_redact_output(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.conversation_index import conversation_positions
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter, contract_digest

    workspace, home, reader_home, foreign_workspace = (tmp_path / name for name in ("project", "home", "reader", "foreign"))
    for directory in (workspace, reader_home, foreign_workspace):
        directory.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    secret = "sk-fixture_secret_that_must_not_display"
    arguments = {"path": "fixture.txt", "content": "private tool argument"}

    async def seed(root, owner, detail):
        turn = CodingReceipts(journal, str(root), parent=owner)
        await turn.open_interactive(llmcore_session_id=owner, display_prompt="Update the file.")
        await turn.add("attempt.settled", "0", step=0, calls=[{
            "id": "same-wire-id", "name": "write_file", "arguments": arguments,
        }])
        await turn.add_call("tool.result", 0, "same-wire-id", executed=True, pending=None, result={
            "tool_name": "write_file", "call_id": "same-wire-id", "success": True,
            "result": {"error": detail, "error_code": "directory_busy", "api_key": secret},
        })
        await turn.add("turn.closed", "", response="The write was blocked.")
        return turn

    first = await seed(workspace, "owner", "First write was blocked.")
    writer = JournalWriter(journal, str(workspace), "owner", INTERACTIVE_DARWIN_RECORDING)
    darwin = DarwinRecording(writer)
    await darwin.open({"prompt": "Read and edit.", "darwin_config": {}},
                      FlyDarwinRoute("deepseek", "fixture", "0" * 64), None)
    effect = {"id": uuid4().hex, "tool": "patch_file", "signature": contract_digest(arguments), "version": 1,
              "workspace": str(workspace), "session": darwin.session_id}
    await darwin.checkpoint(session_id=darwin.session_id, extra={"darwin_effect": {**effect, "state": "started"}})
    await darwin.checkpoint(session_id=darwin.session_id, extra={
        "darwin_effect": {**effect, "state": "succeeded", "evidence": {"content": secret}},
    })
    effect_result = writer.tail
    await darwin.complete({"response": "Darwin edited the file."})
    second = await seed(workspace, "owner", "Second write was blocked.")
    await seed(workspace, "neighbor", "Unrelated write was blocked.")
    foreign = await seed(foreign_workspace, "owner", "Foreign write was blocked.")
    with journal.transaction() as db:
        query, scope = conversation_positions(db, str(workspace), "owner", include_darwin=True)
        effect_position = db.execute(f"SELECT position FROM ({query}) WHERE stream=? AND seq=?",
                                     (*scope, writer.id, effect_result)).fetchone()["position"]
    launcher = Path(sys.executable).with_name("wairu")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as process:
            async with ready_socket(process, endpoint, workspace, request_timeout=10) as client:
                records = [row async for page in client.conversation_pages(first.id) for row in page["records"]]
                left, right = [row for row in records if row["kind"] == "tool.result"]
                assert {left["turn_id"], right["turn_id"]} == {first.id, second.id} and left["seq"] == right["seq"]
                assert right["error_code"] == "directory_busy" and "Second write" not in json.dumps(records)
                position, seq = right["position"], right["seq"]
                report = await client.read_tool_receipt(first.id, position, conversation=True)
                assert report["turn_id"] == second.id and report["receipt"] == seq and "output" not in report
                assert report["error_code"] == "directory_busy" and report["proposal_sequence"] < seq
                first_page = await client.read_tool_receipt(first.id, position, conversation=True, output=True, limit=24)
                page = first_page["output"]
                second_page = await client.read_tool_receipt(first.id, position, conversation=True, output=True,
                                                             offset=page["next_offset"], expected=first_page)
                text = page["text"] + second_page["output"]["text"]
                assert "Second write was blocked." in text and "[REDACTED]" in text
                assert secret not in text and "private tool argument" not in text
                with pytest.raises(HostConnectionError, match="differs from the original"):
                    await client.read_tool_receipt(first.id, left["position"], conversation=True, output=True, expected=first_page)
                with pytest.raises(HostError, match="not a tool result"):
                    await client.read_tool_receipt(first.id, 1, conversation=True)
                with pytest.raises(HostError, match="Unknown stream in this workspace"):
                    await client.read_tool_receipt(foreign.id, seq)
                direct = await client.read_tool_receipt(writer.id, effect_result)
                mixed = await client.read_tool_receipt(first.id, effect_position, conversation=True, include_darwin=True)
                assert mixed == {**direct, "anchor_turn_id": first.id, "position": effect_position}
                assert direct["tool"] == "patch_file" and direct["state"] == "succeeded"
                assert direct["effect"] == effect["id"] and secret not in json.dumps(direct)
                with pytest.raises(HostError, match="metadata only"):
                    await client.read_tool_receipt(writer.id, effect_result, output=True)

                def drive():
                    env = {**os.environ, "HOME": str(reader_home), "TERM": "xterm-256color"}
                    remote = subprocess.run(
                        [str(launcher), "turn", "receipt", second.id, str(seq), "--socket", str(endpoint), "--output", "--json"],
                        cwd=workspace, env=env, capture_output=True, text=True, timeout=16,
                    )
                    assert remote.returncode == 0, remote.stderr
                    report = json.loads(remote.stdout)
                    assert report["turn_id"] == second.id and report["error_code"] == "directory_busy"
                    assert secret not in remote.stdout and "Second write was blocked." in remote.stdout
                    cli = [str(launcher), "turn", "attach", first.id, "--socket", str(endpoint), "--conversation"]
                    log = tmp_path / "receipt-pty.log"
                    with Peer(cli, env, workspace, 35, log) as peer:
                        peer.terminal(f"/tools receipt {position}".encode())
                        peer.terminal(b"Shared host connected")
                        peer.send(f"/tools receipt {position} --output\r".encode())
                        peer.terminal(b"Tool result receipt #")
                        peer.terminal(b"Second write was blocked.")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    captured = log.read_bytes()
                    assert b"[REDACTED]" in captured and secret.encode() not in captured
                    with Peer([*cli, "--include-darwin"], env, workspace, 35, tmp_path / "darwin-receipt.log") as peer:
                        peer.terminal(b"Mixed transcript connected")
                        peer.send(f"/tools receipt {effect_position}\r".encode())
                        peer.terminal(b"Tool result receipt #")
                        peer.terminal(b"patch_file")
                        peer.terminal(b"succeeded")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    direct_cli = [str(launcher), "turn", "attach", writer.id, "--socket", str(endpoint)]
                    with Peer(direct_cli, env, workspace, 35, tmp_path / "darwin-direct-receipt.log") as peer:
                        peer.terminal(b"Shared Darwin")
                        peer.send(f"/tools receipt {effect_result}\r".encode())
                        peer.terminal(b"Tool result receipt #")
                        peer.terminal(b"patch_file")
                        peer.terminal(b"succeeded")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0

                await asyncio.to_thread(drive)

    assert not (reader_home / ".local/share/wairu/journal").exists()


async def test_shared_session_search_pages_and_attaches_without_a_local_journal(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer
    from tests.unit.test_session_history import add_turn

    from wairu.sessions.session_history import browse_sessions, show_session

    workspace, home, observer_home = (tmp_path / name for name in ("project", "home", "observer"))
    workspace.mkdir()
    observer_home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    root = str(workspace)
    for index in range(10):
        add_turn(journal, "large-history", f"Large entry {index}", "😀" * 4_000, workspace=root)
    first = add_turn(journal, "selected-session", "Codec marker original prompt.", "First saved answer.", workspace=root)
    latest = add_turn(journal, "selected-session", "Codec marker later prompt.", "Second saved answer.", workspace=root)
    add_turn(journal, "waiting-session", "Pending session prompt.", workspace=root)
    foreign = add_turn(journal, "foreign-session", "Codec marker foreign prompt.", "Foreign answer.", workspace=str(tmp_path))

    launcher = Path(sys.executable).with_name("wairu-next")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                filters = {"query": "CODEC MARKER", "role": "user", "limit": 1, "by_turn": True}
                matches = await client.browse_conversations(**filters)
                assert matches == browse_sessions(journal, root, **filters)
                assert matches["sessions"][0]["match_turn_id"] == latest
                original_cursor = matches["next_cursor"]
                latest_page = await client.read_conversation_history("selected-session", limit=1)
                assert latest_page == show_session(journal, root, "selected-session", limit=1)
                assert latest_page["turns"][0]["turn_id"] == latest
                pending = await client.browse_conversations(pending_only=True)
                assert [row["session_id"] for row in pending["sessions"]] == ["waiting-session"]
                for session_id, anchor, code in (("foreign-session", None, "not_found"),
                                                 ("selected-session", foreign, "invalid_history")):
                    with pytest.raises(HostError) as exc:
                        await client.read_conversation_history(session_id, at_turn=anchor)
                    assert exc.value.error["code"] == code
                with pytest.raises(HostError) as exc:
                    await client.call("conversation.history.list", workspace=str(tmp_path))
                assert exc.value.error["code"] == "invalid_params"

                frozen = await client.call("conversation.history.show", session_id="large-history", limit=50)
                assert frozen["next_offset"] is not None
                fresh = add_turn(journal, "selected-session", "Codec marker new prompt.", "Third saved answer.", workspace=root)
                async with attach_host(endpoint, workspace=workspace) as second:
                    older = await second.browse_conversations(**filters, cursor=original_cursor)
                    assert older["sessions"][0]["match_turn_id"] == first and older["next_cursor"] is None
                    previous = await second.read_conversation_history("selected-session", limit=1,
                                                                      cursor=latest_page["next_cursor"])
                    assert previous["turns"][0]["turn_id"] == first and previous["resume_turn_id"] == latest
                    with pytest.raises(HostError) as exc:
                        await second.browse_conversations(**{**filters, "query": "different"}, cursor=original_cursor)
                    assert exc.value.error["code"] == "invalid_history"
                    with pytest.raises(HostError) as exc:
                        await second.call("conversation.history.page", snapshot_id=frozen["snapshot_id"],
                                          offset=frozen["next_offset"])
                    assert exc.value.error["code"] == "snapshot_gone"
                    large = await second.read_conversation_history("large-history", limit=50)
                    assert large == show_session(journal, root, "large-history", limit=50)

                async def read_cli(*args):
                    child = await asyncio.create_subprocess_exec(
                        str(launcher), "session", *args, "--socket", str(endpoint), cwd=workspace,
                        env={**os.environ, "HOME": str(observer_home)},
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    output, error = await asyncio.wait_for(child.communicate(), 12)
                    assert child.returncode == 0, error.decode(errors="replace")
                    return json.loads(output)

                assert await read_cli("list", "--pending") == pending
                fresh_matches = await read_cli("search", "codec marker", "--turns", "--role", "user", "--limit", "1")
                assert fresh_matches["sessions"][0]["match_turn_id"] == fresh
                anchored = await read_cli("show", "selected-session", "--at-turn", first, "--limit", "1")
                assert anchored["turns"][0]["turn_id"] == first and anchored["resume_turn_id"] == fresh

                def drive():
                    log = tmp_path / "shared-sessions-terminal.log"
                    cli = [str(launcher), "session", "browse", "codec marker", "--turns", "--socket", str(endpoint)]
                    env = {**os.environ, "HOME": str(observer_home), "TERM": "xterm-256color"}
                    with Peer(cli, env, workspace, 30, log) as peer:
                        peer.terminal(b"Shared host", b"Matching turns")
                        peer.terminal(b"reads the matched turn")
                        peer.send(b"\r")
                        peer.terminal(b"Third saved answer.")
                        peer.send(b"\x1b[D")
                        peer.terminal(b"Second saved answer.")
                        peer.send(b"\r")
                        peer.terminal(b"watching conversation")
                        peer.send(b"\x11")
                        assert peer.process.wait(timeout=8) == 0
                    assert b"Foreign answer." not in log.read_bytes()

                await asyncio.to_thread(drive)
        with local_host(workspace, home, endpoint, "--read-only", command=(str(launcher), "host")) as restarted:
            async with ready_socket(restarted, endpoint, workspace) as client:
                continued = await client.browse_conversations(**filters, cursor=original_cursor)
                assert continued["sessions"][0]["match_turn_id"] == first and continued["next_cursor"] is None
    assert not (observer_home / ".local/share/wairu/journal").exists()
