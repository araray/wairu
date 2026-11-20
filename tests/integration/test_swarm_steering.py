"""Steer a live review from a second process and recover its exact model request."""

import asyncio
import inspect
import json
import multiprocessing
import os
import sys

import pytest

from tests.integration.test_swarm_continuation_recovery import open_swarm
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm


def require_steering():
    from llmcore.api import LLMCore

    if "feedback_messages" not in inspect.signature(LLMCore.fork_session).parameters:
        pytest.skip("requires feedback forks")


async def steering_host(root, started=None, release=None, seen=None, *, pressure=False):
    pending_file = False

    async def generate(*, context, tools=None, **kwargs):
        nonlocal pending_file
        wire = [
            m.model_dump(mode="json", include={"role", "content", "tool_calls", "tool_call_id"})
            for m in context
        ]
        with (root / "wire.jsonl").open("a") as log:
            log.write(json.dumps({"messages": wire, "tools": [t.name for t in tools or []]}) + "\n")
        last = wire[-1]["content"]
        if pressure and last == "Task: Review alpha":
            pending_file = True
            return {"content": "OLD_OBSERVATION " * 12000, "model": "review"}
        if pending_file or last == "Task: Review alpha":
            pending_file = False
            if started is not None:
                started.set()
                assert await asyncio.to_thread(release.wait, 60)
            call = {
                "id": "read-alpha",
                "type": "function",
                "function": {
                    "name": "read_file_lines",
                    "arguments": json.dumps(
                        {"path": str(root / "notes.txt"), "offset": 1, "limit": 1}
                    ),
                },
            }
            return {
                "content": "",
                "model": "review",
                "message": {"content": "", "tool_calls": [call]},
            }
        if seen is not None and last.endswith("First instruction"):
            seen.set()
            await asyncio.Event().wait()
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(root, generate_override=generate)
    if pressure:
        adapter = client.get_provider("fixture")
        adapter.count_tokens.side_effect = lambda text, *args, **kwargs: len(text.split())
        adapter.count_message_tokens.side_effect = lambda msgs, *args, **kwargs: sum(
            20 + len((m.content or "").split()) for m in msgs
        )
    swarm.journal = default_journal()
    return client, swarm


def coordinating_process(root, started, release, seen, pressure):
    os.chdir(root)

    async def run():
        client, swarm = await steering_host(root, started, release, seen, pressure=pressure)
        try:
            result = await swarm.run("review pair", "Review {{item}}", ["alpha", "beta"])
            assert result["ok"], result
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("cut", ["before_send", "after_send", "pruned_history"])
async def test_cli_steering_across_coordinator_death(tmp_path, monkeypatch, cut):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "notes.txt").write_text("original file evidence\n")
    ctx = multiprocessing.get_context("spawn")
    pressure = cut == "pruned_history"
    started, release, seen = (ctx.Event() for _ in range(3))
    process = ctx.Process(
        target=coordinating_process, args=(tmp_path, started, release, seen, pressure)
    )
    process.start()
    journal = default_journal()
    workspace = str(tmp_path)
    try:
        assert await asyncio.to_thread(started.wait, 35), process.exitcode
        batch = journal.streams(workspace, "swarm")[0]["id"]

        async def steer(text, token):
            args = [
                sys.executable,
                "-c",
                "from wairu.cli.main import main; main()",
                "swarm",
                "steer",
                batch,
                text,
                "--parent",
                "parent",
                "--member",
                "1",
                "--generation",
                "1",
                "--message-id",
                token,
            ]
            run = await asyncio.create_subprocess_exec(*args, stdout=-1, stderr=-1)
            output, err = await asyncio.wait_for(run.communicate(), 20)
            assert run.returncode == 0, err.decode()
            return json.loads(output)

        first = await steer("First instruction", "first")
        assert first == await steer("First instruction", "first")
        second = await steer("Second instruction", "second")
        assert second["sequence"] > first["sequence"]
        if cut != "before_send":
            release.set()
            assert await asyncio.to_thread(seen.wait, 15), read_swarm(journal, workspace, batch)
            (tmp_path / "notes.txt").write_text("new file evidence after crash\n")
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert not process.is_alive()
    client, swarm = await steering_host(tmp_path, pressure=pressure)
    try:
        before = read_swarm(journal, workspace, batch)
        messages = before["members"][0]["messages"]
        assert [m["state"] for m in messages] == [
            "unconfirmed" if cut != "before_send" else "queued",
            "queued",
        ]
        assert "instruction" not in json.dumps(messages)
        assert not (await swarm.resume(batch, members=[1]))["ok"]
        peer = await swarm.resume(batch)
        assert [m["ordinal"] for m in peer["members"]] == [2] and peer["unresolved_attempts"]
        if cut != "before_send":
            # Mutate the private prefix through the producer store. A rejected recovery
            # must leave the generation and the original queue intact.
            with journal.transaction() as db:
                entry = db.execute(
                    "SELECT checkpoint FROM swarm_deliveries WHERE message=?", (first["sequence"],)
                ).fetchone()
            frozen = await client.get_session(
                json.loads(entry["checkpoint"])["history"]["session_id"]
            )
            if pressure:
                assert any("OLD_OBSERVATION" in (m.content or "") for m in frozen.messages)
            original = frozen.model_copy(deep=True)
            await client.delete_messages(
                frozen.id, [next(m.id for m in frozen.messages if m.role == "tool")]
            )
            refused = await swarm.resume(batch, members=[1], generation=2, retry_unknown=True)
            assert "admitted prefix" in refused["error"]
            assert read_swarm(journal, workspace, batch)["generation"] == 2
            await client._session_manager.save_session(original)
        recovered = await swarm.resume(batch, members=[1], generation=2, retry_unknown=True)
        assert recovered["ok"], recovered
        assert recovered["members"][0]["transcript"]["messages"] >= 7
        final = read_swarm(journal, workspace, batch)
        assert final["state"] == "completed"
        receipts = final["members"][0]["messages"]
        assert [r["state"] for r in receipts] == ["delivered", "delivered"]
        expected = [{"generation": 1, "state": "unconfirmed"}] if cut != "before_send" else []
        assert receipts[0]["attempts"] == [*expected, {"generation": 3, "state": "delivered"}]
        assert receipts[1]["attempts"] == [{"generation": 3, "state": "delivered"}]
        sends = [json.loads(line) for line in (tmp_path / "wire.jsonl").read_text().splitlines()]
        targeted = [s for s in sends if s["messages"][-1]["content"].endswith("First instruction")]
        assert len(targeted) == (2 if cut != "before_send" else 1)
        assert targeted[0] == targeted[-1]
        if pressure:
            assert all(
                "OLD_OBSERVATION" not in (m["content"] or "") for m in targeted[0]["messages"]
            )
        group = targeted[-1]["messages"][-3:]
        assert [m["role"] for m in group] == ["assistant", "tool", "user"]
        assert group[0]["tool_calls"][0]["id"] == group[1]["tool_call_id"] == "read-alpha"
        assert "original file evidence" in group[1]["content"]
        assert sends[-1]["messages"][-1]["content"] == "Second instruction"
        assert (
            len(
                [
                    m
                    for m in sends[-1]["messages"]
                    if (m["content"] or "").endswith("First instruction")
                ]
            )
            == 1
        )
        peers = [s for s in sends if s["messages"][-1]["content"] == "Task: Review beta"]
        assert len(peers) == 1 and "instruction" not in repr(peers[0]["messages"][-1])
    finally:
        await client.close()
