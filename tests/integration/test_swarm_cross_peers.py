"""Deliver a native observation from a continued worker across batch generations."""

import asyncio
import json
import time

from typer.testing import CliRunner

from tests.integration.test_swarm_continuation_recovery import open_swarm
from tests.integration.test_swarm_steering import require_steering
from wairu.cli.main import app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.subagents import SubagentResult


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
