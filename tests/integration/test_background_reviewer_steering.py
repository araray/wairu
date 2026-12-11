"""Drive reviewed parent instructions through the real detached reviewer loop."""

import asyncio
import json
import sys
import tomllib
from pathlib import Path
from threading import Event

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _new,
    _prompt,
    _wait_for_cut,
    acp,
)
from tests.integration.test_process_jobs import settled
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_inbox import read_message
from wairu.sessions.swarm_job_results import wait_for_swarm
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import operator_parent
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link

_CUT_AFTER_SEND = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    if kind == 'tool.result' and wire_id == 'send-instruction' and body['result']['success']:
        Path('instruction-queued').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
async def test_parent_reconciles_one_instruction_after_detached_reviewer_finishes(plan_host):
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    base = tomllib.loads(config)["providers"]["deepseek"]["base_url"].removesuffix("/v1")
    route = f"reviewer/{transport.MODEL}"
    await asyncio.to_thread(profile.write_text, config + (
        '\n[wairu.plugins.jobs]\nenabled=true\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
        f'[providers.reviewer]\ntype="deepseek"\napi_key="{transport.KEY}"\n'
        f'base_url="{base}/review/v1"\ndefault_model="{transport.MODEL}"\nthinking="disabled"\n'
    ))
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    private_prompt = "Begin the independent review in the background."
    instruction = "Use the earlier file result to verify the value before finishing."
    rejected = "This declined text must not be sent."
    paused, release = Event(), Event()
    admissions, acknowledgements, received = [], [], []
    proposals = {
        "Try the review from another conversation.": ("foreign", 1, rejected),
        "Try a stale generation.": ("stale", 2, rejected),
        "Propose an instruction for me to decline.": ("deny", 1, rejected),
        "Give the running reviewer the follow-up.": ("send-instruction", 1, instruction),
    }

    def answer(body):
        messages = body["messages"]
        last = messages[-1]["content"]
        names = {tool["function"]["name"] for tool in body.get("tools", ())}
        if transport.TITLE in json.dumps(messages) and not names:
            return "Running reviewer instruction"
        if last == private_prompt:
            return "launch", "start_swarm_review", {
                "description": "Review answer fixtures", "items": ["Alpha", "Beta"],
                "prompt_template": "Inspect {{item}}.", "model": route,
            }
        if "steer_swarm" in names:
            for prompt, (wire, generation, text) in proposals.items():
                if last.endswith(prompt):
                    return wire, "steer_swarm", {"job_id": admissions[0]["job_id"], "member": 1,
                                                 "generation": generation, "instruction": text}
            for wire, expected in (("send-instruction", None), ("deny", "denied"),
                                   ("stale", "Stale generation"), ("foreign", "Unknown local job"), ("launch", None)):
                if len(feedback := transport.native_feedback(messages, wire)) == 2:
                    if expected is not None:
                        assert expected in feedback[1][1]
                    else:
                        destination = admissions if wire == "launch" else acknowledgements
                        destination.append(json.loads(feedback[1][1]))
                    return "The request settled."

        assert names == {"read_file_lines"}
        assert model.requests[-1]["path"] == "/review/v1/chat/completions" and body["model"] == transport.MODEL
        assert private_prompt not in json.dumps(messages) and rejected not in json.dumps(messages)
        if last == "Task: Inspect Beta.":
            return "Beta finished. GOAL_COMPLETE"
        if last == "Task: Inspect Alpha.":
            return "source", "read_file_lines", {"path": "answer.py", "limit": 1}
        [call, result] = transport.native_feedback(messages, "source")
        assert call[1] == "read_file_lines" and "1|value = 1" in result[1]
        if instruction in last:
            received.append(last)
            return "Alpha verified the original file value. GOAL_COMPLETE"

        def complete_first_step():
            paused.set()
            if not release.wait(90):
                raise ValueError("The editor test never released the reviewer")
            return "Initial review complete. GOAL_COMPLETE"

        return complete_first_step

    model.answer = answer

    class ReviewingEditor(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            if tool_call.title == "steer_swarm":
                review = json.loads(tool_call.content[0].content.text)
                assert review["job_id"] == admissions[0]["job_id"]
                assert review["batch_id"] == admissions[0]["batch_id"]
                assert review["member"] == review["generation"] == 1
                assert review["model"] == route
                if review["instruction"] == rejected:
                    self.permissions.append(tool_call)
                    return {"outcome": {"outcome": "selected", "optionId": "reject-once"}}
                assert review["instruction"] == instruction
            return await super().request_permission(session_id, tool_call, options, **kwargs)

    editor = ReviewingEditor(workspace)
    try:
        async with acp.spawn_agent_process(
            editor, sys.executable, "-c", _CUT_AFTER_SEND, *command[1:], "acp",
            cwd=workspace, env=env, use_unstable_protocol=True,
        ) as (connection, process):
            session = await _new(connection, workspace)
            jobs = ProcessJobs(journal, workspace, session)
            assert (await _prompt(connection, session, private_prompt)).stop_reason == "end_turn"
            [admission] = admissions
            job_id, batch = admission["job_id"], admission["batch_id"]
            assert await asyncio.to_thread(paused.wait, 20)
            snapshot = await wait_for_swarm(journal, jobs, job_id, [1], 0)
            assert snapshot["members"][0]["state"] == "started"
            other = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            assert (await _prompt(connection, other, "Try the review from another conversation.")).stop_reason == "end_turn"
            for request in ("Try a stale generation.", "Propose an instruction for me to decline."):
                assert (await _prompt(connection, session, request)).stop_reason == "end_turn"
            assert "messages" not in read_swarm(journal, str(workspace), batch)["members"][0]
            pending = asyncio.create_task(_prompt(connection, session, "Give the running reviewer the follow-up."))
            try:
                await _wait_for_cut(pending, workspace / "instruction-queued")
                [queued] = read_swarm(journal, str(workspace), batch)["members"][0]["messages"]
                assert queued["state"] == "queued" and "text" not in queued
                process.kill()
                await process.wait()
            finally:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
    finally:
        release.set()

    assert (await asyncio.to_thread(settled, jobs, job_id))["returncode"] == 0
    roster = read_swarm(journal, str(workspace), batch)
    alpha, beta = roster["members"]
    [delivered] = alpha["messages"]
    assert delivered["sequence"] == queued["sequence"] and delivered["state"] == "delivered"
    assert alpha["result"]["summary"] == "Alpha verified the original file value."
    assert beta["result"]["summary"] == "Beta finished." and "messages" not in beta
    assert len(received) == 1
    assert read_message(journal, str(workspace), operator_parent(workspace), batch, queued["message_id"])["text"] == instruction

    successor = EditorClient(workspace)
    traces = workspace / "traces"
    await asyncio.to_thread(traces.mkdir)
    async with acp.spawn_agent_process(
        successor, *command, "acp", "--trace-dir", str(traces), cwd=workspace, env=env, use_unstable_protocol=True,
    ) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
    assert [request.title for request in editor.permissions] == ["start_swarm_review", "steer_swarm", "steer_swarm"]
    assert not successor.permissions
    [ack] = acknowledgements
    assert ack["message_id"] == delivered["message_id"] and ack["sequence"] == delivered["sequence"]
    assert read_swarm(journal, str(workspace), batch)["members"][0]["messages"] == [delivered]
    [capture] = traces.glob("*.jsonl")
    trace = await asyncio.to_thread(inspect_trace, capture)
    [link] = [row for row in trace["effect_links"] if row["kind"] == "effect.succeeded"]
    detail = await asyncio.to_thread(inspect_effect_link, journal, str(workspace), trace["turn_id"], link)
    assert detail["disposition"] == "Reviewer instruction queued" and detail["inbox_sequence"] == ack["sequence"]
    assert (detail["batch_id"], detail["member"], detail["generation"]) == (batch, 1, 1)
    assert instruction not in json.dumps(detail)
