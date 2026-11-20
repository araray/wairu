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
