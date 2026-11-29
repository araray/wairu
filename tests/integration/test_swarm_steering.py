"""Steer a live review from a second process and recover its exact model request."""

import asyncio
import inspect
import json
import multiprocessing
import os
import sys
from pathlib import Path

import pytest

from tests.integration.test_companion_socket import COMMAND
from tests.integration.test_swarm_continuation_recovery import open_swarm
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm


def require_steering():
    from llmcore.api import LLMCore

    if "feedback_messages" not in inspect.signature(LLMCore.fork_session).parameters:
        pytest.skip("requires feedback forks")


async def test_owner_steers_the_selected_review_and_returns_to_the_chat_draft(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    require_steering()
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock

    from wairu.tui.avui_app import WairuAvui

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "notes.txt").write_text("current evidence\n")
    entered, release = asyncio.Event(), asyncio.Event()
    guidance = "Check the new requirement."
    draft = "Keep the unsent chat draft."
    received = []

    async def generate(*, context, **kwargs):
        last = context[-1].content
        if last == "Task: Review alpha":
            entered.set()
            await release.wait()
            return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
                "id": "alpha-read", "type": "function", "function": {
                    "name": "read_file_lines", "arguments": json.dumps({"path": str(tmp_path / "notes.txt")}),
                },
            }]}}
        if guidance in last:
            received.append(context[-2].tool_call_id)
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(tmp_path, generate_override=generate)

    class Parent:
        _swarm = swarm

        def get_transcript(self):
            return []

        def attach_ui(self, ui):
            pass

        async def _chat(self, prompt):
            self.result = await swarm.run("Review", "Review {{item}}", ["alpha", "beta"])

    session = Parent()
    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(session, backend)
    emitter = EventEmitter(lambda: 1, VirtualClock(), "owner-roster-message")
    mounted = asyncio.create_task(host.run())

    def keypress(key):
        backend.push_event(emitter.emit("input.key.pressed", {"key": key, "repeat": False}))

    def type_text(text):
        backend.push_event(emitter.emit("input.text", {"text": text}))

    async def wait_for(check):
        async with asyncio.timeout(5):
            while not check():
                await asyncio.sleep(0.01)

    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text("Review both")
        assert host.composer.submit()
        await asyncio.wait_for(entered.wait(), 5)
        host.composer.set_text(draft)
        keypress("F2")
        await wait_for(lambda: host.swarm_roster is not None and "m Message" in backend.plain_text())
        view = host.swarm_roster
        keypress("Down")
        await wait_for(lambda: view.graph.selected_node.task_id == f"{view.batch}/1")
        discarded = await view._action("swarm.steer.member", {"generation": 1, "member": 1, "text": "Discard me"})
        view.composer.set_text(f"/withdraw 1 1 {discarded['sequence']}")
        assert view.composer.submit()
        await wait_for(lambda: "Withdrew message" in backend.plain_text() and not view.composer.value)
        type_text("m")
        await wait_for(lambda: view.composer.value == "1 1 ")
        with pytest.raises(ValueError, match="generation changed"):
            await view._action("swarm.steer.member", {"generation": 2, "member": 1, "text": guidance})
        type_text(guidance)
        keypress("Enter")
        await wait_for(lambda: "Queued message" in backend.plain_text())
        keypress("Esc")
        await wait_for(lambda: host.swarm_roster is None)
        assert host.composer.value == draft
        release.set()
        await wait_for(host.turn.done)
        assert session.result["ok"]
        assert received == ["alpha-read"]
        roster = read_swarm(swarm.journal, str(tmp_path), view.batch)
        assert [row["state"] for row in roster["members"][0]["messages"]] == ["withdrawn", "delivered"]
        assert "messages" not in roster["members"][1]
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await mounted
        await client.close()


async def test_live_broadcast_tracks_two_workers_and_a_closed_inbox(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "notes.txt").write_text("current evidence\n")
    guidance = "Inspect the revised requirement."
    entered = {name: asyncio.Event() for name in ("alpha", "beta")}
    release = {name: asyncio.Event() for name in entered}
    seen = []

    async def generate(*, context, **kwargs):
        last = context[-1].content
        if last.startswith("Task: Review "):
            name = last.removeprefix("Task: Review ")
            if name in entered:
                entered[name].set()
                await release[name].wait()
                return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
                    "id": name, "type": "function", "function": {
                        "name": "read_file_lines", "arguments": json.dumps({"path": str(tmp_path / "notes.txt")}),
                    },
                }]}}
        elif guidance in last:
            tool = context[-2]
            assert tool.role == "tool" and context[-3].tool_calls[0]["id"] == tool.tool_call_id
            assert "current evidence" in tool.content and last.count(guidance) == 1
            seen.append(tool.tool_call_id)
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(tmp_path, generate_override=generate, max_parallel=3)
    swarm.journal = default_journal()
    work = asyncio.create_task(swarm.run("Review", "Review {{item}}", ["alpha", "beta", "completed"]))
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 12)
        [row] = swarm.journal.streams(str(tmp_path), "swarm")
        batch = row["id"]
        async with asyncio.timeout(12):
            while True:
                roster = await asyncio.to_thread(read_swarm, swarm.journal, str(tmp_path), batch)
                if roster["members"][2]["state"] == "completed":
                    break
                await asyncio.sleep(0.025)
        async with (connect_host(tmp_path, command=COMMAND) as writer,
                    connect_host(tmp_path, command=COMMAND, read_only=True) as reader):
            with pytest.raises(HostError) as denied:
                await reader.broadcast_swarm(batch, "check", 1, guidance)
            assert denied.value.error["code"] == "forbidden"
            admitted = await writer.broadcast_swarm(batch, "check", 1, guidance)
            assert [member["state"] for member in admitted["recipients"]] == ["queued", "queued", "skipped"]
            release["alpha"].set()
            async with asyncio.timeout(12):
                while True:
                    partial = await reader.swarm_broadcast(batch, "check")
                    if partial["recipients"][0]["state"] == "delivered":
                        break
                    await asyncio.sleep(0.025)
            assert [row["state"] for row in partial["recipients"]] == ["delivered", "queued", "skipped"]
            assert guidance not in json.dumps(partial)
            assert await writer.broadcast_swarm(batch, "check", 1, guidance) == admitted
            release["beta"].set()
            assert (await asyncio.wait_for(work, 12))["ok"]
            end = await reader.swarm_broadcast(batch, "check")
            assert [row["state"] for row in end["recipients"]] == ["delivered", "delivered", "skipped"]
        assert seen == ["alpha", "beta"]
    finally:
        for event in release.values():
            event.set()
        if not work.done():
            work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        await client.close()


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


async def test_operator_steers_stable_worker_after_transfer_and_reopens_original_receipt(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "notes.txt").write_text("current evidence\n")
    journal, workspace = default_journal(), str(tmp_path)

    async def cli(*args, error=None):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "from wairu.cli.main import main; main()", "swarm",
            *args, stdout=-1, stderr=-1,
        )
        try:
            out, err = await asyncio.wait_for(process.communicate(), 20)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if error:
            assert process.returncode == 2 and error in err.decode(), err.decode()
            return None
        assert process.returncode == 0, err.decode()
        return json.loads(out)

    original_client, original = await open_swarm(tmp_path)
    original.journal = journal
    try:
        first = await original.run("first", "Review {{item}}", ["alpha", "beta"])
        assert first["ok"], first
        worker = first["members"][1]["agent_id"]
        assert worker.endswith("/2")
    finally:
        await original_client.close()
    previous = await cli("address", worker, "--parent", "parent")
    assert previous["target"] == worker and not previous["accepts_messages"]

    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def generate(*, context, **kwargs):
        wire = [m.model_dump(mode="json", include={"role", "content", "tool_calls", "tool_call_id"})
                for m in context]
        seen.append(wire)
        if wire[-1]["content"].endswith("Review the current seam"):
            started.set()
            await release.wait()
            return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
                "id": "read-current", "type": "function",
                "function": {"name": "read_file_lines", "arguments": json.dumps({
                    "path": str(tmp_path / "notes.txt"), "offset": 1, "limit": 1,
                })},
            }]}}
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, successor = await open_swarm(tmp_path, generate_override=generate)
    successor.journal = journal
    run = asyncio.create_task(successor.run(
        "next batch", "Review {{item}}", ["gamma"],
        resume_agent_ids={worker: "Review the current seam"},
    ))
    tell = ("steer-worker", worker, "Use the new reading", "--parent", "parent", "--message-id", "check")
    try:
        await asyncio.wait_for(started.wait(), 12)
        address = await cli("address", worker, "--parent", "parent")
        assert address["worker_id"] == worker and address["target"].endswith("/1")
        assert address["generation"] == 1 and address["accepts_messages"]
        await cli("address", address["target"], "--parent", "parent", error="original stable worker ID")
        await cli(*tell, "--target", previous["target"], "--generation", "1", error="Stale worker address")
        await cli("address", worker, "--parent", "other", error="Unknown worker")
        args = (*tell, "--target", address["target"], "--generation", "1")
        message = {
            "worker_id": worker, "target": address["target"], "generation": 1,
            "message_id": "check", "text": "Use the new reading",
        }
        async with connect_host(tmp_path, command=COMMAND) as companion:
            assert await companion.call("swarm.address", worker_id=worker) == address
            with pytest.raises(HostError) as conflict:
                await companion.call("swarm.steer", **{**message, "target": previous["target"]})
            assert conflict.value.error["code"] == "conflict"
            discard = await companion.call("swarm.steer", **{**message, "message_id": "discard", "text": "Ignore me"})
            withdrawal = {
                "batch_id": address["batch_id"], "member": 1, "generation": 1, "sequence": discard["sequence"],
            }
            cancelled = await companion.call("swarm.steer.withdraw", **withdrawal)
            assert cancelled["state"] == "withdrawn"
            assert cancelled == await companion.call("swarm.steer.withdraw", **withdrawal)
            receipt = await companion.call("swarm.steer", **message)
        assert receipt == await cli(*args)
        queued = await cli("worker-message", worker, "check", "--parent", "parent")
        assert queued["state"] == "queued" and queued["target"] == address["target"]
        release.set()
        assert (await asyncio.wait_for(run, 18))["ok"]
        addressed = [wire for wire in seen if wire[-1]["content"].endswith("Use the new reading")]
        [messages] = addressed
        assistant, reply, instruction = messages[-3:]
        assert assistant["tool_calls"][0]["id"] == reply["tool_call_id"] == "read-current"
        assert "current evidence" in reply["content"] and instruction["role"] == "user"
        [sibling] = [wire for wire in seen if wire[-1]["content"].endswith("Review gamma")]
        assert "Use the new reading" not in json.dumps(sibling)
        assert "current evidence" not in json.dumps(sibling) and "read-current" not in json.dumps(sibling)
        final = await successor.run("third batch", resume_agent_ids={worker: "Summarize outcomes"})
        assert final["ok"], final
        new_address = await cli("address", worker, "--parent", "parent")
        assert new_address["target"] != address["target"]
        assert receipt == await cli(*args)
        found = await cli("worker-message", worker, "check", "--parent", "parent")
        assert found["state"] == "delivered" and found["target"] == address["target"]
        async with connect_host(tmp_path, command=COMMAND, read_only=True) as companion:
            assert "swarm.steer.withdraw" not in companion.hello["capabilities"]
            with pytest.raises(HostError, match="read-only"):
                await companion.call("swarm.steer.withdraw", **withdrawal)
            withdrawn = await companion.call("swarm.steer.status", worker_id=worker, message_id="discard")
            assert withdrawn["state"] == "withdrawn" and withdrawn["withdrawn_generation"] == 1
            assert "text" not in withdrawn and "Ignore me" not in json.dumps(seen)
            status = await companion.call("swarm.steer.status", worker_id=worker, message_id="check")
            assert status == {key: value for key, value in found.items() if key != "text"}
        roster = read_swarm(journal, workspace, address["batch_id"])
        [withdrawn, message] = roster["members"][0]["messages"]
        assert withdrawn["state"] == "withdrawn" and withdrawn["attempts"] == []
        assert message["client_message_id"] == "check" and message["worker_id"] == worker
        assert "Use the new reading" not in json.dumps(message)
    finally:
        release.set()
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
        await client.close()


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

        async def inbox_command(*command):
            launcher = Path(sys.executable).with_name("wairu-next")
            entry = [str(launcher)] if launcher.is_file() else [
                sys.executable, "-c", "from wairu.cli.main import main; main()",
            ]
            args = [*entry, "swarm", *command, "--parent", "parent", "--member", "1", "--generation", "1"]
            run = await asyncio.create_subprocess_exec(*args, stdout=-1, stderr=-1)
            output, err = await asyncio.wait_for(run.communicate(), 20)
            assert run.returncode == 0, err.decode()
            return json.loads(output)

        discarded = await inbox_command("steer", batch, "Withdraw this direction", "--message-id", "discarded")
        withdrawal = await inbox_command("withdraw", batch, str(discarded["sequence"]))
        assert withdrawal["state"] == "withdrawn"
        first = await inbox_command("steer", batch, "First instruction", "--message-id", "first")
        assert first == await inbox_command("steer", batch, "First instruction", "--message-id", "first")
        second = await inbox_command("steer", batch, "Second instruction", "--message-id", "second")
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
        assert [m["state"] for m in messages] == ["withdrawn",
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
        assert [r["state"] for r in receipts] == ["withdrawn", "delivered", "delivered"]
        assert receipts[0]["attempts"] == [] and receipts[0]["withdrawn_generation"] == 1
        expected = [{"generation": 1, "state": "unconfirmed"}] if cut != "before_send" else []
        assert receipts[1]["attempts"] == [*expected, {"generation": 3, "state": "delivered"}]
        assert receipts[2]["attempts"] == [{"generation": 3, "state": "delivered"}]
        sends = [json.loads(line) for line in (tmp_path / "wire.jsonl").read_text().splitlines()]
        assert "Withdraw this direction" not in json.dumps(sends)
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
