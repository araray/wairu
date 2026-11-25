"""Deliver a native observation from a continued worker across batch generations."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.integration.test_shared_spending import (
    DEEP,
    _create_llmcore,
    create,
    make_guarded_swarm,
    routes,  # noqa: F401 - pinned_routes dependency
)
from tests.integration.test_shared_spending import pinned_routes as _pinned_routes
from tests.integration.test_swarm_continuation_recovery import open_swarm
from tests.integration.test_swarm_steering import require_steering
from wairu.cli.main import app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_broadcast import read_broadcast
from wairu.sessions.swarm_peer_groups import create_peer_group, link_peer_workers, revoke_peer_group
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.subagents import SubagentResult

pinned_routes = _pinned_routes


async def test_native_cross_group_observation_reaches_receiver_after_its_tool_result(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "contract.txt").write_text("Current contract\n")
    journal, workspace = default_journal(), str(tmp_path)

    def cli(*args):
        result = CliRunner().invoke(app, ["swarm", *args, "--parent", "parent"])
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    def native(name, identifier, arguments):
        return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
            "id": identifier, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}}

    done = {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}
    group = cli("peer-group-create")["group_id"]
    entered, release = asyncio.Event(), asyncio.Event()
    received = []

    async def receive(*, context, **kwargs):
        if context[-1].content.endswith("Task: Review receiver"):
            entered.set()
            await release.wait()
            return native("read_file_lines", "current-contract", {
                "path": str(tmp_path / "contract.txt"), "limit": 1,
            })
        if "Cross-batch finding" in context[-1].content:
            request, evidence, prompt = context[-3:]
            assert request.tool_calls[0]["id"] == evidence.tool_call_id == "current-contract"
            assert "Current contract" in evidence.content
            received.append(json.loads(prompt.content.split("evidence):\n", 1)[1]))
        return done

    recv_client, receiver = await open_swarm(tmp_path, generate_override=receive)
    receiver.journal = journal
    receiver.set_enabled(True, peer_group=group)
    batch = SwarmReceipts(journal, workspace, "parent")
    _, policy = receiver.plugin.review_scope()
    await batch.record("open", "batch.opened", {
        "version": 1, "description": "review receiving branch", "session_id": "parent",
        "items": ["receiver", "sibling"], "prompt_template": "Review {{item}}", "policy": policy,
        "steering": 1, "member_control": 1, "peer_group": group,
        "generation_deadline": time.time() + 300,
    })
    await batch.member_event(1, SubagentResult(error="Earlier failure"))
    await batch.member_event(2, SubagentResult(ok=True))
    await batch.record("close", "batch.closed", {"state": "partial"})
    target = f"{batch.id}/1"

    async def send(*, context, tools=None, **kwargs):
        last = context[-1].content
        if last.endswith("Review continued source"):
            assert {"list_peer_workers", "send_worker_observation"} <= {tool.name for tool in tools}
            return native("list_peer_workers", "find-peer", {})
        feedback = next((m for m in reversed(context) if m.role == "tool"), None)
        if feedback and feedback.tool_call_id == "find-peer":
            assert "send_worker_observation" in {tool.name for tool in tools}
            assert target in feedback.content and '"generation": 2' in feedback.content
            return native("send_worker_observation", "send-peer", {
                "worker": target, "target": target, "generation": 2, "text": "Cross-batch finding",
            })
        if feedback and feedback.tool_call_id == "send-peer":
            assert '"success": true' in feedback.content or '"sequence":' in feedback.content
        return done

    send_client, sender = await open_swarm(tmp_path, generate_override=send)
    sender.journal = journal
    sender.set_enabled(True, peer_group=group)
    task = None
    try:
        initial = await sender.run("source branch", "Review {{item}}", ["alpha", "source"])
        assert initial["ok"], initial
        worker = initial["members"][1]["agent_id"]
        assert worker.endswith("/2")
        linked = cli("link-peers", group, worker, target)
        assert linked["sender"] == worker and linked["recipient"] == target
        task = asyncio.create_task(receiver.resume(batch.id, members=[1]))
        await asyncio.wait_for(entered.wait(), timeout=12)
        continued = await sender.run(
            "continue source", resume_agent_ids={worker: "Review continued source"},
        )
        assert continued["ok"], continued
        source = continued["batch_id"]
        [receipt] = read_swarm(journal, workspace, source)["members"][0]["sent_messages"]
        assert receipt["state"] == "queued" and receipt["target_generation"] == 2
        assert cli("revoke-peer-group", group)["revoked"]
        release.set()
        assert (await asyncio.wait_for(task, timeout=12))["ok"]
        [envelope] = received
        assert envelope == {
            "kind": "peer", "worker_id": worker, "batch_id": source, "member": 1, "generation": 1,
            "group_id": group, "observation": "Cross-batch finding",
        }
        [outgoing] = read_swarm(journal, workspace, source)["members"][0]["sent_messages"]
        [incoming] = read_swarm(journal, workspace, batch.id)["members"][0]["messages"]
        assert outgoing["state"] == incoming["state"] == "delivered"
        assert incoming["sequence"] == outgoing["sequence"] == receipt["sequence"]
        assert incoming["attempts"] == [{"generation": 2, "state": "delivered"}]
    finally:
        release.set()
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await send_client.close()
        await recv_client.close()


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded-replay"])
async def test_native_peer_broadcast_reaches_two_separate_batches(tmp_path, monkeypatch, request, guarded):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    path = tmp_path / "contract.txt"
    path.write_text("Current contract\n")
    journal, workspace = default_journal(), str(tmp_path)
    group = create_peer_group(journal, workspace, "parent")
    observation = "The revised contract changes the input column."
    done = {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}
    clients, tasks, targets, deliveries, receipts = [], [], [], [], []
    lost = []
    receiver_started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    sender_started, linked = asyncio.Event(), asyncio.Event()

    def native(name, wire, arguments):
        return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
            "id": wire, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}}

    def receiver(index):
        async def generate(*, context, **kwargs):
            last = context[-1].content
            if last.endswith("Review target"):
                receiver_started[index].set()
                await release[index].wait()
                return native("read_file_lines", "current", {"path": str(path)})
            if observation in last:
                request, result, user = context[-3:]
                assert request.tool_calls[0]["id"] == result.tool_call_id == "current"
                assert "Current contract" in result.content
                deliveries.append((index, json.loads(user.content.split("evidence):\n", 1)[1])))
            return done

        return generate

    async def sender(*, context, tools, **kwargs):
        if context[-1].content.endswith("Review sender"):
            assert "broadcast_worker_observation" in {tool.name for tool in tools}
            sender_started.set()
            await linked.wait()
            return native("list_peer_workers", "find", {})
        feedback = next((m for m in reversed(context) if m.role == "tool"), None)
        if feedback and feedback.tool_call_id == "find":
            assert "broadcast_worker_observation" in {tool.name for tool in tools}
            addresses = json.loads(feedback.content)["recipients"]
            assert {row["worker_id"] for row in addresses} == set(targets)
            by_worker = {row["worker_id"]: row for row in addresses}
            return native("broadcast_worker_observation", "send", {
                "recipients": [by_worker[worker] for worker in reversed(targets)], "text": observation,
            })
        if feedback and feedback.tool_call_id == "send":
            receipts.append(json.loads(feedback.content))
        return done

    async def launch(description, generate, item):
        client, swarm = await open_swarm(tmp_path, generate_override=generate)
        clients.append(client)
        swarm.journal = journal
        swarm.set_enabled(True, peer_group=group)
        task = asyncio.create_task(swarm.run(description, "Review {{item}}", [item, "sibling"]))
        tasks.append(task)
        return swarm, task

    async def start_guarded_sender():
        from wairu.sessions.swarm_peers import PeerMessenger

        config, calls = request.getfixturevalue("pinned_routes")
        calls.stream_workers = True

        async def respond(body, default):
            assert body["stream"]
            result = await sender(
                context=[SimpleNamespace(**message) for message in body["messages"]],
                tools=[SimpleNamespace(name=tool["function"]["name"]) for tool in body.get("tools", ())],
            )
            return {"role": "assistant", **result.get("message", {"content": result["content"]})}

        real_send = PeerMessenger.send

        async def lose_result(messenger, *args, **kwargs):
            receipt = await real_send(messenger, *args, **kwargs)
            if kwargs.get("tool_name") == "broadcast_worker_observation" and messenger.inbox.generation == 1:
                assert kwargs["guarded"].spend["attempt"]
                lost.append(receipt)
                raise OSError("The committed broadcast result was lost")
            return receipt

        monkeypatch.setattr(PeerMessenger, "send", lose_result)
        calls.scripted_reply = respond
        client = await _create_llmcore(config, "deepseek", "deepseek-fixture")
        clients.append(client)
        budget = create("0.0003")
        swarm = await make_guarded_swarm(config, client, journal, budget, "parent", "deepseek")
        swarm.dispatcher.coding_loop = True
        swarm.set_enabled(True, peer_group=group, budget_id=budget, routes=[DEEP], guarded_streams=True)
        task = asyncio.create_task(swarm.run("source", "Review {{item}}", ["sender", "sibling"], model=DEEP))
        tasks.append(task)
        return swarm, task, calls

    try:
        for index in range(2):
            swarm, _ = await launch(f"receiver-{index}", receiver(index), "target")
            await asyncio.wait_for(receiver_started[index].wait(), 12)
            targets.append(f"{swarm._active_batch[0].id}/1")
        if guarded:
            publisher, publishing, calls = await start_guarded_sender()
        else:
            publisher, publishing = await launch("source", sender, "sender")
        await asyncio.wait_for(sender_started.wait(), 12)
        source = publisher._active_batch[0].id
        worker = f"{source}/1"
        for target in targets:
            await asyncio.to_thread(link_peer_workers, journal, workspace, "parent", group, worker, target)
        linked.set()
        outcome = await asyncio.wait_for(publishing, 12)
        if guarded:
            assert not outcome["ok"] and "outcome_unknown" in outcome["members"][0]["error"]
            assert len(lost) == 1 and not receipts
            await asyncio.to_thread(revoke_peer_group, journal, workspace, "parent", group)
            previous_calls = len(calls)
            resumed = await publisher.resume(source, members=[1])
            assert resumed["ok"], resumed
            assert len(calls) == previous_calls + 1 and receipts == lost
        else:
            assert outcome["ok"], outcome
        [ack] = receipts
        assert [row["worker_id"] for row in ack["recipients"]] == list(reversed(targets))
        assert [row["state"] for row in ack["recipients"]] == ["queued", "queued"]
        release[0].set()
        assert (await asyncio.wait_for(tasks[0], 12))["ok"]
        partial = read_swarm(journal, workspace, source)["members"][0]["sent_messages"]
        assert [row["state"] for row in partial] == ["queued", "delivered"]
        status = read_broadcast(journal, workspace, "parent", source, ack["broadcast_id"])
        assert [row["state"] for row in status["recipients"]] == ["queued", "delivered"]
        with pytest.raises(ValueError, match="Unknown broadcast"):
            read_broadcast(journal, workspace, "parent", targets[0].split("/")[0], ack["broadcast_id"])
        release[1].set()
        assert (await asyncio.wait_for(tasks[1], 12))["ok"]
        final = read_swarm(journal, workspace, source)["members"][0]["sent_messages"]
        assert [row["state"] for row in final] == ["delivered", "delivered"]
        assert {row["broadcast_id"] for row in final} == {ack["broadcast_id"]}
        for worker_id in targets:
            incoming, = read_swarm(journal, workspace, worker_id.split("/")[0])["members"][0]["messages"]
            assert incoming["broadcast_id"] == ack["broadcast_id"]
        assert [index for index, _ in deliveries] == [0, 1]
        assert all(envelope["worker_id"] == worker and envelope["observation"] == observation for _, envelope in deliveries)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for client in clients:
            await client.close()
