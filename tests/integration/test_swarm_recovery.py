"""Kill a coordinator between real child turns and recover from its committed roster."""

import asyncio
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.tool_dispatch import ToolDispatcher


async def make_swarm(root, parent="parent", *, started=None, roots=None):
    class Provider:
        async def chat(self, message, **kwargs):
            item = message.split()[-1]
            with (root / "invocations").open("a") as calls:
                calls.write(item + "\n")
            if started is not None and item == "beta":
                started.set()
                await asyncio.Event().wait()
            return f"reviewed {item} GOAL_COMPLETE"

    provider = Provider()
    files = FilesPlugin({"allowed_dirs": [str(root)] if roots is None else roots})
    await files.initialize()
    dispatcher = ToolDispatcher(provider, parent, tools=files.get_tools())
    plugin = SubagentsPlugin({"max_parallel": 1})
    await plugin.initialize()
    plugin.set_llmcore(provider)
    plugin.configure_parent(dispatcher=dispatcher)
    swarm = LocalSwarm(dispatcher, plugin, journal=SessionJournal(root / "journal"))
    swarm.set_enabled(True)
    return swarm


def start_coordinator(root, started):
    async def run():
        os.chdir(root)
        swarm = await make_swarm(root, started=started)
        await swarm.run("review", "Review {{item}}", ["alpha", "beta", "gamma"])

    asyncio.run(run())


async def test_recover_queued_then_explicitly_retry_unknown_after_process_death(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    process = ctx.Process(target=start_coordinator, args=(tmp_path, started))
    process.start()
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(Path.cwd().resolve())
    try:
        assert await asyncio.to_thread(started.wait, 30)
        batch = journal.streams(workspace, "swarm")[0]["id"]
        roster = read_swarm(journal, workspace, batch)
        assert [m["state"] for m in roster["members"]] == ["completed", "started", "queued"]
        recovering = await make_swarm(tmp_path)
        assert "coordinator" in (await recovering.resume(batch))["error"]
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert not process.is_alive()
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta"]

    other_session = await make_swarm(tmp_path, parent="other")
    assert "original parent" in (await other_session.resume(batch))["error"]
    wider_roots = await make_swarm(tmp_path, roots=[])
    assert "policy differs" in (await wider_roots.resume(batch))["error"]

    commands = REPLCommandHandler(SimpleNamespace(_swarm=recovering, active_engine="lite"))
    await commands.handle(f"/swarm resume {batch}")
    roster = read_swarm(journal, workspace, batch)
    assert roster["state"] == "partial" and roster["generation"] == 2
    assert [m["state"] for m in roster["members"]] == ["completed", "started", "completed"]
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma"]

    await commands.handle(f"/swarm resume {batch} --retry-unknown")
    roster = read_swarm(journal, workspace, batch)
    assert roster["state"] == "completed" and roster["generation"] == 3
    assert all(m["state"] == "completed" for m in roster["members"])
    assert roster["members"][1]["history"] == [{"generation": 1, "state": "started"}]
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma", "beta"]
    assert not (await recovering.resume(batch))["ok"]


def run_controlled_batch(root, started):
    from wairu.sessions.journal import default_journal

    async def run():
        os.chdir(root)
        swarm = await make_swarm(root, started=started)
        swarm.journal = default_journal()
        result = await swarm.run("review", "Review {{item}}", ["alpha", "beta", "gamma", "delta"])
        assert [m["ordinal"] for m in result["members"]] == [1, 2, 3, 4]
        assert not result["ok"]

    asyncio.run(run())


async def test_second_process_stops_active_and_queued_members_while_siblings_finish(
    tmp_path, monkeypatch
):
    import json

    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    host = ctx.Process(target=run_controlled_batch, args=(tmp_path, started))
    host.start()
    journal = default_journal()
    try:
        assert await asyncio.to_thread(started.wait, 30)
        batch = journal.streams(str(tmp_path), "swarm")[0]["id"]
        cli = CliRunner()

        def stop(member, generation=1):
            return cli.invoke(
                app,
                ["swarm", "stop", batch, "--member", str(member), "--generation", str(generation)],
            )

        assert stop(2, generation=2).exit_code != 0
        assert stop(1).exit_code != 0
        assert stop(5).exit_code != 0
        first = stop(3)
        assert first.exit_code == 0, first.output
        assert json.loads(first.stdout) == json.loads(stop(3).stdout)
        assert stop(2).exit_code == 0
        await asyncio.to_thread(host.join, 10)
        assert host.exitcode == 0
        status = cli.invoke(app, ["swarm", "status", batch])
        roster = json.loads(status.stdout)
        assert [m["state"] for m in roster["members"]] == [
            "completed",
            "cancelled",
            "cancelled",
            "completed",
        ]
        assert all(m["result"]["usage"]["partial"] for m in roster["members"][1:3])
        assert roster["members"][1]["result"]["session_id"]
        assert roster["state"] == "partial"
        assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "delta"]
        assert stop(4).exit_code != 0
        assert json.loads(stop(3).stdout) == json.loads(first.stdout)
        recovered = await make_swarm(tmp_path)
        recovered.journal = journal
        assert "No eligible members" in (await recovered.resume(batch, retry_unknown=True))["error"]
        sibling = tmp_path / "other"
        sibling.mkdir()
        monkeypatch.chdir(sibling)
        assert stop(2).exit_code != 0
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)


async def test_durable_stop_before_coordinator_death_fences_retry_unknown(tmp_path, monkeypatch):
    import signal

    import pytest

    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_control import request_member_stop

    if not hasattr(signal, "SIGSTOP"):
        pytest.skip("requires suspending the coordinator before it can observe the stop")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    host = ctx.Process(target=run_controlled_batch, args=(tmp_path, started))
    host.start()
    journal = default_journal()
    try:
        assert await asyncio.to_thread(started.wait, 30)
        os.kill(host.pid, signal.SIGSTOP)
        await asyncio.to_thread(os.waitpid, host.pid, os.WUNTRACED)
        batch = journal.streams(str(tmp_path), "swarm")[0]["id"]
        request_member_stop(journal, str(tmp_path), batch, 2, 1)
        assert read_swarm(journal, str(tmp_path), batch)["members"][1]["state"] == "stop_requested"
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    recovered = await make_swarm(tmp_path)
    recovered.journal = journal
    result = await recovered.resume(batch, retry_unknown=True)
    assert result["prior_member_stops"] and not result["ok"]
    assert [m["ordinal"] for m in result["members"]] == [3, 4]
    roster = read_swarm(journal, str(tmp_path), batch)
    assert roster["generation"] == 2 and roster["state"] == "partial"
    assert roster["members"][1]["state"] == "stop_unconfirmed"
    assert (tmp_path / "invocations").read_text().splitlines() == [
        "alpha",
        "beta",
        "gamma",
        "delta",
    ]


async def test_old_generation_stop_committed_during_resume_fences_first_send(tmp_path, monkeypatch):
    from wairu.sessions.swarm_control import request_member_stop
    from wairu.sessions.swarm_receipts import SwarmReceipts

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    workspace = str(tmp_path)
    receipt = SwarmReceipts(swarm.journal, workspace, "parent")
    _, policy = swarm.plugin.review_scope()
    await receipt.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "member_control": 1,
            "items": ["alpha", "beta"],
            "prompt_template": "Review {{item}}",
            "description": "review",
            "session_id": "parent",
            "policy": policy,
        },
    )
    with monkeypatch.context() as old_client:
        old_client.setattr(swarm.plugin, "review_items", lambda *args: None)
        assert "requires selected-member stop support" in (await swarm.resume(receipt.id))["error"]

    record = SwarmReceipts.record

    async def stop_after_roster_read(self, command, kind, body):
        if kind == "batch.resumed":
            request_member_stop(self.journal, workspace, self.id, 1, generation=1)
        await record(self, command, kind, body)

    monkeypatch.setattr(SwarmReceipts, "record", stop_after_roster_read)
    result = await swarm.resume(receipt.id)
    assert not result["ok"] and result["members"][0]["cancelled"]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta"]
    roster = read_swarm(swarm.journal, workspace, receipt.id)
    assert roster["members"][0]["history"][0]["stop_requested_at"] > 0
    assert roster["members"][1]["state"] == "completed"


async def test_selected_retry_is_atomic_generation_fenced_and_preserves_skipped_work(
    tmp_path, monkeypatch
):
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    receipt = SwarmReceipts(swarm.journal, str(tmp_path), "parent")
    _, policy = swarm.plugin.review_scope()
    await receipt.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "items": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "prompt_template": "Review {{item}}",
            "description": "recover",
            "session_id": "parent",
            "policy": policy,
            "member_control": 1,
        },
    )
    await receipt.member_event(1, SubagentResult(ok=True))
    await receipt.member_event(2, SubagentResult(error="failed"))
    await receipt.member_event(3, None)
    await receipt.member_event(5, SubagentResult(cancelled=True))
    await receipt.record("close", "batch.closed", {"state": "partial"})
    commands = REPLCommandHandler(SimpleNamespace(_swarm=swarm, active_engine="lite"))
    for args in (
        "--member 4 --member 1",
        "--member 4 --member 6",
        "--member 3",
        "--member 5 --retry-unknown",
        "--member 4 --member 4",
        "--member 4 --generation 2",
        "--member",
        "--generation -1",
    ):
        await commands.handle(f"/swarm resume {receipt.id} {args}")
        assert read_swarm(swarm.journal, str(tmp_path), receipt.id)["generation"] == 1
        assert not (tmp_path / "invocations").exists()
    await commands.handle(f"/swarm resume {receipt.id} --member 4 --generation 1 --member 2")
    roster = read_swarm(swarm.journal, str(tmp_path), receipt.id)
    assert roster["state"] == "partial" and roster["generation"] == 2
    assert [m["state"] for m in roster["members"]] == [
        "completed",
        "completed",
        "started",
        "completed",
        "cancelled",
    ]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta", "delta"]
    assert (
        "Stale"
        in (await swarm.resume(receipt.id, members=[3], generation=1, retry_unknown=True))["error"]
    )
    recovered = await swarm.resume(receipt.id, members=[3], generation=2, retry_unknown=True)
    assert recovered["prior_member_stops"] and [m["ordinal"] for m in recovered["members"]] == [3]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta", "delta", "gamma"]
