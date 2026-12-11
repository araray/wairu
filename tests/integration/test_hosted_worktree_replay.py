"""Exercise Darwin phase replay across real managed file effects and process cuts."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.sessions.journal import JournalWriter, SessionJournal, contract_digest
from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.tool_dispatch import tool_argument_schema, validate_tool_arguments
from wairu.sessions.worktrees import Worktrees

RUN = "bc68af65973d4e9fabd69c7dce76cbfd"
CATEGORY = "hosted-replay-fixture"
WRITE_CUT = 73


class Prompts:
    def get_template(self, name):
        return SimpleNamespace(active_version=SimpleNamespace(content_hash=name))

    def render_messages(self, name, values):
        return [{"role": "system", "content": name}, {"role": "user", "content": json.dumps(values)}]


async def drive(root, stage):
    from llmcore.agents.cognitive.hosted_replay import HostedPhaseReceipt, HostedReplay
    from llmcore.agents.cognitive.hosted_tools import (
        HostedToolDeferred,
        HostedToolModelReply,
        describe_hosted_darwin_tools,
        run_hosted_darwin_tools,
    )
    from llmcore.models import Tool, ToolCall, ToolResult

    repo = root / "source"
    journal = SessionJournal(root / "journal")
    worktrees = Worktrees(journal, repo)
    writer = JournalWriter(journal, str(repo), "fixture-owner", CATEGORY, RUN)
    with writer.claim():
        if stage == "open":
            assignment = worktrees.create(root / "assignment", "main", ["assigned.txt"])["assignment"]
            binding = worktrees.bind_worker(assignment)
            await writer.record("open", "run.opened", {"binding": binding})
        rows = list(journal.replay(str(repo), CATEGORY, RUN))
        writer.tail = rows[-1]["seq"]
        checkout = WorkerCheckout(worktrees, rows[0]["body"]["binding"])
        plugin = FilesPlugin({"allowed_dirs": [str(checkout.root)]})
        await plugin.initialize()
        plugin.worker_checkout = checkout
        selected = {item.name: item for item in plugin.get_tools() if item.name in {"read_file_lines", "patch_file"}}
        tools = tuple(Tool(name=d.name, description=d.description, parameters=tool_argument_schema(d))
                      for d in selected.values())

        receipts = tuple(HostedPhaseReceipt.model_validate_json(json.dumps(row["body"]))
                         for row in rows if row["kind"] == "model.returned")
        started = {row["body"]["effect_id"]: row["body"] for row in rows if row["kind"] == "effect.started"}
        settled = {row["body"]["effect_id"]: row["body"] for row in rows if row["kind"] == "effect.returned"}
        awaiting = next((row["body"] for row in rows if row["kind"] == "effect.awaiting_owner"), None)
        revision = None
        read = ToolCall(id="provider-read", name="read_file_lines", arguments={"path": "assigned.txt"})
        patch = ToolCall(id="provider-patch", name="patch_file", arguments={
            "path": "assigned.txt", "old_string": "state=pending", "new_string": "state=done",
        })

        async def model(intent):
            await writer.record(intent.request_id + ":sent", "model.sent", {"model_call": intent.ordinal})
            if intent.operation == "cognitive.plan":
                return HostedToolModelReply("Plan:\n1. Read, patch, and verify.\nReasoning:\nPrivate plan text.")
            if intent.operation == "cognitive.reflect":
                return HostedToolModelReply("Evaluation: Private reflection text.\nProgress: 10%\nStep_Completed: no")
            if intent.ordinal in (2, 4, 6):
                call = patch if intent.ordinal == 4 else read
                return HostedToolModelReply("Thought: Private decision text.", tool_calls=(call,))
            assert any("state=done" in message.content for message in intent.messages)
            return HostedToolModelReply("Final Answer: Verified state=done.")

        async def save_model(receipt):
            await writer.record(receipt.request_id + ":returned", "model.returned", receipt.model_dump(mode="json"))

        def identity(request):
            return {"effect_id": request.call.id, "proposal_sha256": contract_digest({
                "request": request.model_request_id, "wire_id": request.provider_call_id,
                "call": request.call.model_dump(mode="json"),
            })}

        def restore_read(result):
            nonlocal revision
            revision = json.loads(result.content)["revision"]

        async def execute(request):
            call = request.call
            admitted = identity(request)
            definition = selected[call.name]
            validate_tool_arguments(call.arguments, tool_argument_schema(definition), label=call.name)
            arguments = dict(call.arguments)
            if call.name == "patch_file":
                if stage == "open":
                    await writer.record(call.id + ":await", "effect.awaiting_owner", admitted)
                    raise HostedToolDeferred("approval_pending")
                assert awaiting == admitted and stage in ("cut-settled", "cut-unknown") and revision
                arguments["expected_revision"] = revision
                await writer.record(call.id + ":approved", "effect.approved", admitted)
            await writer.record(call.id + ":started", "effect.started", {**admitted, "name": call.name})
            outcome = await definition.handler(**arguments)
            assert "error" not in outcome, outcome
            result = ToolResult(tool_call_id=call.id, content=json.dumps(outcome, sort_keys=True))
            if stage == "cut-unknown" and call.name == "patch_file":
                os._exit(WRITE_CUT)
            await writer.record(call.id + ":returned", "effect.returned", {**admitted, "name": call.name,
                                                                           "result": result.model_dump(mode="json")})
            if stage == "cut-settled" and call.name == "patch_file":
                os._exit(WRITE_CUT)
            if call.name == "read_file_lines":
                restore_read(result)
            return result

        async def reconcile(request):
            expected = identity(request)
            prior = settled.get(request.call.id)
            if prior:
                assert all(prior[key] == value for key, value in expected.items())
                result = ToolResult.model_validate(prior["result"])
                if request.call.name == "read_file_lines":
                    restore_read(result)
                return result
            dispatched = started.get(request.call.id)
            if dispatched:
                assert all(dispatched[key] == value for key, value in expected.items())
                raise HostedToolDeferred("effect_unconfirmed")
            return await execute(request)

        registry = Prompts()
        result = await run_hosted_darwin_tools(
            registry=registry, descriptor=describe_hosted_darwin_tools(registry, replayable=True), run_id=RUN,
            question="Update and verify the assigned file.", context="Only assigned.txt may be changed.",
            provider="fixture", model="fixture", tools=tools, max_iterations=6, max_model_attempts=12,
            max_tool_attempts=3, planning_mode="first", request_model=model, request_tool=execute,
            replay=HostedReplay(save_model, receipts, reconcile),
        )
        print(json.dumps({"status": result.status, "response": result.response, "model_requests": result.model_requests}))


@pytest.mark.parametrize("unknown", [False, True], ids=["settled-write", "unconfirmed-write"])
def test_managed_file_write_is_not_dispatched_twice_after_process_death(tmp_path, unknown):
    pytest.importorskip("llmcore.agents.cognitive.hosted_replay")
    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "assigned.txt").write_text("state=pending\n")
    (repo / "untouched.txt").write_text("leave this file alone\n")
    for args in (("init", "-qb", "main"), ("add", "."), ("commit", "-qm", "fixture files")):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        *args], check=True, capture_output=True, timeout=30)

    def process(stage, expected=0):
        result = subprocess.run([sys.executable, "-B", __file__, str(tmp_path), stage], capture_output=True,
                                text=True, timeout=90)
        assert result.returncode == expected, (result.stdout, result.stderr)
        return json.loads(result.stdout) if expected == 0 else None

    first = process("open")
    assert first["status"] == "approval_pending" and first["model_requests"] == 4
    assigned = tmp_path / "assignment/assigned.txt"
    assert assigned.read_text() == "state=pending\n"
    process("cut-unknown" if unknown else "cut-settled", WRITE_CUT)
    assert assigned.read_text() == "state=done\n"
    reopened = process("reopen")
    assert reopened["status"] == ("effect_unconfirmed" if unknown else "returned")
    if not unknown:
        assert reopened["response"] == "Verified state=done."
    assert (repo / "assigned.txt").read_text() == "state=pending\n"
    assert (tmp_path / "assignment/untouched.txt").read_bytes() == (repo / "untouched.txt").read_bytes()
    rows = list(SessionJournal(tmp_path / "journal").replay(str(repo), CATEGORY, RUN))
    writes = [row for row in rows if row["kind"] == "effect.started" and row["body"]["name"] == "patch_file"]
    assert len(writes) == 1
    assert [row["body"]["model_call"] for row in rows if row["kind"] == "model.sent"] == list(
        range(1, 5 if unknown else 9)
    )
    assert all("Private" not in row["body"]["text"] for row in rows if row["kind"] == "model.returned")


if __name__ == "__main__":
    asyncio.run(drive(Path(sys.argv[1]), sys.argv[2]))
