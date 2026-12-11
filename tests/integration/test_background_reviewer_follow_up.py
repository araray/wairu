"""Follow the same scoped reviewer through installed editor and shell entry points."""

import asyncio
import json
import tomllib
from pathlib import Path
from uuid import uuid4

import pytest

from tests.integration.test_acp_recorded import EditorClient, _new, _prompt
from tests.integration.test_process_jobs import settled
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_job_results import wait_for_swarm
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import operator_manifest

REGRESSION = "wairu/subagents/roles/regression"


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("mixed", [False, True], ids=["follow-only", "mixed"])
async def test_scoped_follow_up_keeps_worker_history_and_rejects_a_moved_source(plan_host, mixed):
    workspace, connect, model, transport, command, env = plan_host
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    base_url = tomllib.loads(config)["providers"]["deepseek"]["base_url"].removesuffix("/v1")
    route = f"reviewer/{transport.MODEL}"
    await asyncio.to_thread(profile.write_text, config + (
        '\n[wairu.plugins.jobs]\nenabled=true\n'
        '[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
        f'[providers.reviewer]\ntype="deepseek"\napi_key="{transport.KEY}"\n'
        f'base_url="{base_url}/review/v1"\ndefault_model="{transport.MODEL}"\nthinking="disabled"\n'
    ))
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    original = "Launch the review fixtures."
    follow = "Ask Alpha about its saved file evidence."
    foreign = "Try to continue a reviewer from a different conversation."
    stale = "Review this follow-up before admitting it."
    native_assignment = "Recheck your earlier native file read."
    cli_assignment = "Check your saved recheck once more."
    stale_assignment = "This obsolete follow-up must not reach a reviewer."
    fresh = "Review Gamma for regression coverage."
    refused_fresh = "This obsolete fresh assignment must stay undispatched."
    first_finding = "Alpha verified the file."
    admitted, worker_requests = {}, []
    reviewed, proceed = asyncio.Event(), asyncio.Event()
    agent = None
    follow_tool = "start_swarm_review" if mixed else "follow_swarm_review"

    def answer(body):
        messages = body["messages"]
        last = messages[-1]["content"]
        names = {tool["function"]["name"] for tool in body.get("tools", ())}
        if transport.TITLE in json.dumps(messages) and not names:
            return "Scoped follow-up"
        if last.endswith(original):
            return "start", "start_swarm_review", {
                "description": "Review two fixtures", "prompt_template": "Inspect {{item}}.",
                "items": ["Alpha", "Beta"], "model": route,
            }
        for prompt, wire, assignment in ((follow, "follow", native_assignment), (foreign, "foreign", native_assignment),
                                         (stale, "stale", stale_assignment)):
            if last.endswith(prompt):
                assert agent and follow_tool in names
                args = {"resume_agent_ids": {agent: assignment}}
                if mixed:
                    args.update(description="Continue Alpha and test a fresh reviewer", prompt_template="{{item}}",
                                items=[refused_fresh if wire == "stale" else fresh],
                                model=f"deepseek:{transport.MODEL}", member_roles=[REGRESSION])
                return wire, follow_tool, args
        for wire in ("stale", "foreign", "follow", "start"):
            if len(feedback := transport.native_feedback(messages, wire)) == 2:
                if wire == "foreign":
                    assert "from this conversation" in feedback[1][1]
                    return "That reviewer is out of scope."
                assert wire not in admitted
                admitted[wire] = json.loads(feedback[1][1])
                return "Review job admitted."

        worker_requests.append(last)
        assert names == {"read_file_lines"}
        assert all(prompt not in json.dumps(messages) for prompt in (original, follow, stale, foreign))
        assert body["model"] == transport.MODEL
        if last == f"Task: {fresh}":
            assert model.requests[-1]["path"] == "/v1/chat/completions"
            assert not transport.native_feedback(messages, "source")
            assert first_finding not in json.dumps(messages)
            assert "Trace the changed behavior from an existing caller" in messages[0]["content"]
            return "Gamma checked regression coverage. GOAL_COMPLETE"
        assert refused_fresh not in last and model.requests[-1]["path"] == "/review/v1/chat/completions"
        if last == "Task: Inspect Beta.":
            return "Beta finished. GOAL_COMPLETE"
        if last == "Task: Inspect Alpha.":
            return "source", "read_file_lines", {"path": "answer.py", "limit": 1}
        [call, result] = transport.native_feedback(messages, "source")
        assert call[1] == "read_file_lines" and "1|value = 1" in result[1]
        if last.endswith(native_assignment):
            assert first_finding in json.dumps(messages)
            return "Alpha reopened its original evidence. GOAL_COMPLETE"
        if last.endswith(cli_assignment):
            assert "Alpha reopened its original evidence." in json.dumps(messages)
            return "Alpha preserved both review turns. GOAL_COMPLETE"
        assert not last.endswith(stale_assignment)
        return first_finding + " GOAL_COMPLETE"

    model.answer = answer

    class ReviewingEditor(EditorClient):
        hold = False

        async def request_permission(self, session_id, tool_call, options, **kwargs):
            if self.hold and tool_call.title == follow_tool:
                reviewed.set()
                await proceed.wait()
            return await super().request_permission(session_id, tool_call, options, **kwargs)

    editor = ReviewingEditor(workspace)
    async with connect(editor) as (connection, _):
        session = await _new(connection, workspace)
        jobs = ProcessJobs(journal, workspace, session)
        assert (await _prompt(connection, session, original)).stop_reason == "end_turn"
        seed = admitted["start"]
        assert (await asyncio.to_thread(settled, jobs, seed["job_id"]))["returncode"] == 0
        first = await wait_for_swarm(journal, jobs, seed["job_id"], [1], 0)
        [reviewer] = first["members"]
        agent = reviewer["agent_id"]
        assert agent == f"{seed['batch_id']}/1" and reviewer["summary"] == first_finding

        other = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
        count = len(worker_requests)
        assert (await _prompt(connection, other, foreign)).stop_reason == "end_turn"
        assert len(worker_requests) == count and not ProcessJobs(journal, workspace, other).list()
        assert (await _prompt(connection, session, follow)).stop_reason == "end_turn"
        successor = admitted["follow"]
        assert (await asyncio.to_thread(settled, jobs, successor["job_id"]))["returncode"] == 0
        transferred = await wait_for_swarm(journal, jobs, successor["job_id"], [1], 0)
        [kept] = transferred["members"]
        assert kept["agent_id"] == agent and kept["summary"] == "Alpha reopened its original evidence."
        opening = operator_manifest(journal, str(workspace), successor["batch_id"])
        [source] = opening["continuations"]
        assert source["source_id"] == agent and source["generation"] == 1
        assert opening["policy"]["readers"] == {"read_file_lines": [str(workspace)]}
        if mixed:
            [current, newcomer] = read_swarm(journal, str(workspace), successor["batch_id"])["members"]
            assert current["agent_id"] == agent and "role" not in current
            assert newcomer["agent_id"] == f"{successor['batch_id']}/2"
            role = newcomer["role"]
            assert role["id"] == REGRESSION and newcomer["result"]["summary"] == "Gamma checked regression coverage."
            preview = json.loads(editor.permissions[-1].content[0].content.text)
            assert preview["role_revisions"] == {REGRESSION: f"{REGRESSION}@{role['sha256']}"}

        editor.hold = True
        waiting = asyncio.create_task(_prompt(connection, session, stale))
        try:
            await asyncio.wait_for(reviewed.wait(), timeout=10)
            request_id = uuid4().hex

            def cli(instruction):
                return transport.invoke(command[0], [*command[1:], "swarm", "follow", agent, instruction,
                                                     "--request-id", request_id], env, workspace, 25)

            code, timeout, stdout, stderr = await asyncio.to_thread(cli, cli_assignment)
            assert code == 0 and not timeout, stderr.decode()
            cli_admission = json.loads(stdout)
        finally:
            proceed.set()
            await waiting
        refused = admitted["stale"]
        assert (await asyncio.to_thread(settled, jobs, refused["job_id"]))["returncode"] != 0
        assert operator_manifest(journal, str(workspace), refused["batch_id"]) is None
        assert not any(stale_assignment in call or refused_fresh in call for call in worker_requests)
        [current] = read_swarm(journal, str(workspace), cli_admission["batch_id"])["members"]
        assert current["agent_id"] == agent and current["result"]["summary"] == "Alpha preserved both review turns."

        calls = len(model.requests)
        code, timeout, stdout, stderr = await asyncio.to_thread(cli, cli_assignment)
        assert code == 0 and not timeout, stderr.decode()
        assert json.loads(stdout)["submission_reused"] and len(model.requests) == calls
        code, timeout, _, stderr = await asyncio.to_thread(cli, "Changed follow-up")
        assert code != 0 and not timeout and b"different swarm submission" in stderr

    assert [request.title for request in editor.permissions] == ["start_swarm_review", follow_tool, follow_tool]
