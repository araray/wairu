"""Kill a reviewer while consuming peer evidence and resume from its exact private prefix."""

import asyncio
import inspect
import json
import multiprocessing
import os

import pytest

from tests.integration.test_swarm_continuation_recovery import open_swarm
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_receipts import read_swarm


async def host(root, seen=None):
    started, peer_sent = asyncio.Event(), asyncio.Event()

    async def generate(*, context, tools=None, **kwargs):
        messages = [
            m.model_dump(mode="json", include={"role", "content", "tool_calls", "tool_call_id"})
            for m in context
        ]
        last = messages[-1]["content"]
        reader = next((t for t in tools or [] if t.name == "read_file_lines"), None)
        with (root / "peer-wire.jsonl").open("a") as stream:
            stream.write(
                json.dumps({
                    "messages": messages, "tools": [t.name for t in tools or []],
                    "reader_parameters": reader.parameters if reader else None,
                }) + "\n"
            )
        name = None
        if last.endswith("Review receiver"):
            started.set()
            await peer_sent.wait()
            name, args = "read_file_lines", {"path": str(root / "notes.txt")}
            if reader and "tail_lines" in reader.parameters["properties"]:
                args["tail_lines"] = 1
        elif last.endswith("Review sender"):
            await started.wait()
            name, args = (
                "send_peer_message",
                {"member": 1, "generation": 1, "text": "Check the old file."},
            )
        elif "Observation from a peer reviewer" in last and seen is not None:
            seen.set()
            await asyncio.Event().wait()
        elif any(m["role"] == "tool" and "peer:" in m["content"] for m in messages):
            peer_sent.set()
        if name:
            return {
                "content": "",
                "model": "review",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": name,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
            }
        return {"content": "Checked. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(root, generate_override=generate, max_parallel=2)
    swarm.dispatcher.coding_loop = True
    return client, swarm


def coordinator(root, seen):
    os.chdir(root)
    historic_reader = root / "historic-reader"
    if historic_reader.exists():
        from tests.integration.test_coding_recovery import install_historic_reader

        version = historic_reader.read_text()
        install_historic_reader("" if version == "column" else version)

    async def run():
        client, swarm = await host(root, seen)
        try:
            swarm.set_enabled(True, allow_peers=True)
            await swarm.run("joint review", "Review {{item}}", ["receiver", "sender"])
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("historic_reader", [None, "column", "revision", "forward"])
async def test_active_peer_observation_restores_its_native_group_and_sender(tmp_path, monkeypatch, historic_reader):
    from llmcore.api import LLMCore

    if "feedback_messages" not in inspect.signature(LLMCore.fork_session).parameters:
        pytest.skip("requires steering-capable producer")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "notes.txt").write_text("older history\nevidence before death")
    if historic_reader:
        (tmp_path / "historic-reader").write_text(historic_reader)
    ctx = multiprocessing.get_context("spawn")
    seen = ctx.Event()
    child = ctx.Process(target=coordinator, args=(tmp_path, seen))
    child.start()
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    try:
        assert await asyncio.to_thread(seen.wait, 30), child.exitcode
        batch = journal.streams(workspace, "swarm")[0]["id"]
        async with asyncio.timeout(10):
            while read_swarm(journal, workspace, batch)["members"][1]["state"] != "completed":
                await asyncio.sleep(0.02)
        owner = submit_message(
            journal,
            workspace,
            "parent",
            batch,
            1,
            1,
            "owner-correction",
            "Use the earlier evidence.",
        )
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
    assert not child.is_alive()
    (tmp_path / "notes.txt").write_text("evidence after death")
    client, swarm = await host(tmp_path)
    try:

        def roster():
            return read_swarm(journal, workspace, batch)

        msg, next_msg = roster()["members"][0]["messages"]
        assert msg["state"] == "unconfirmed" and msg["source"]["member"] == 2
        assert next_msg["sequence"] == owner["sequence"] and next_msg["state"] == "queued"
        missing = await swarm.resume(batch, members=[1], generation=1, retry_unknown=True)
        assert "peer-messages" in missing["error"] and roster()["generation"] == 1
        swarm.set_enabled(True, allow_peers=True)
        assert not (await swarm.resume(batch, members=[1], generation=1))["ok"]
        async with asyncio.timeout(15):
            result = await swarm.resume(batch, members=[1], generation=1, retry_unknown=True)
        assert result["ok"], result
        if not historic_reader and "observe_tool_results" in inspect.signature(client.chat_with_usage).parameters:
            [read] = read_receipts(journal, workspace, batch)
            assert (read["member"], read["generation"], read["source"]) == (1, 1, "notes.txt")
            assert (read["first"], read["last"]) == (2, 2)
            assert read["confirmation"] is None
            # The recovered provider sees a copy of the tool result in a new fork.
            # Neither that replay nor the sender's peer text is a newly executed read.
            assert roster()["members"][0]["history"][0]["file_reads"] == {
                "confirmed": 0, "unconfirmed": 1
            }
            assert all("file_reads" not in member for member in roster()["members"])
        confirmed = roster()["members"][0]["messages"]
        assert [m["state"] for m in confirmed] == ["delivered", "delivered"]
        assert confirmed[0]["attempts"] == [
            {"generation": 1, "state": "unconfirmed"},
            {"generation": 2, "state": "delivered"},
        ]
        sends = [json.loads(s) for s in (tmp_path / "peer-wire.jsonl").read_text().splitlines()]
        steered = [
            s for s in sends if "Observation from a peer reviewer" in s["messages"][-1]["content"]
        ]
        assert len(steered) == 2 and steered[0] == steered[1]
        properties = steered[1]["reader_parameters"]["properties"]
        assert ("column_offset" in properties) == (historic_reader != "column")
        assert ("expected_revision" in properties) == (historic_reader != "column")
        assert ("max_chars" in properties) == (historic_reader in {None, "forward"})
        assert ("tail_lines" in properties) == (historic_reader is None)
        roles = steered[1]["messages"][-3:]
        assert [m["role"] for m in roles] == ["assistant", "tool", "user"]
        assert "evidence before death" in roles[1]["content"]
        if historic_reader is None:
            assert "2|evidence before death" in roles[1]["content"] and "older history" not in roles[1]["content"]
        assert "evidence after death" not in json.dumps(sends)
        assert sends[-1]["messages"][-1]["content"] == "Use the earlier evidence."
        assert sum(s["messages"][-1]["content"].endswith("Review sender") for s in sends) == 1
    finally:
        await client.close()
