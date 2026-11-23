"""Drive approval, detached launch and interrupted replay through the ACP CLI."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import EditorClient, _initialize, _new, _prompt, acp
from tests.integration.test_process_jobs import PYTHON, settled, until
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ProcessJobs

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")

_CUT = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    if kind == 'tool.result' and wire_id == 'build':
        assert body['result']['result']['job_id']
        Path('job-admitted').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""


async def test_acp_job_completion_goes_only_to_the_subscribed_session(plan_host):
    workspace, connect, model, _, _, _ = plan_host
    informed, silent = EditorClient(workspace), EditorClient(workspace)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    async with connect(informed) as (connection, _), connect(silent) as (other, _):
        session = await _new(connection, workspace, notices=True)
        unrelated = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
        await _initialize(other)
        await other.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        jobs = ProcessJobs(journal, workspace, session)
        job = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", "print('build log'); raise SystemExit(3)"],
                                       label="Build docs"))["job_id"]
        await asyncio.wait_for(informed.background_notice.wait(), timeout=10)
        observed = [(sid, item) for sid, item in informed.updates if item.session_update == "notice"]
        [(destination, notice)] = observed
        assert destination == session and "Build docs" in notice.title
        completion = notice.field_meta["wairu.dev/jobCompletion"]
        assert (completion["id"], completion["sequence"], completion["returncode"]) == (job, 1, 3)
        reply = await _prompt(other, session, f"/jobs read {job}")
        assert reply.stop_reason == "end_turn"
        assert any(update.session_update == "agent_message_chunk" and "build log" in update.content.text
                   for _, update in silent.updates)
        with pytest.raises(acp.RequestError):
            await _prompt(connection, unrelated, f"/jobs stop {job}")
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        await asyncio.sleep(1.15)
        assert len([item for _, item in informed.updates if item.session_update == "notice"]) == 1
        assert not silent.background_notice.is_set() and not model.requests


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("interrupted", [False, True])
async def test_native_job_approval_and_receipt_survive_agent_restart(plan_host, interrupted):
    workspace, connect, model, transport, command, env = plan_host
    config = Path(command[-1])
    old = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, old + '\n[wairu.plugins.jobs]\nenabled=true\n')
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Detached build fixture"
        if feedback := transport.native_feedback(messages, "build"):
            returned.append(json.loads(feedback[1][1]))
            return "The build is running independently."
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert {"start_job", "list_jobs", "stop_job", "read_job"}.issubset(names)
        code = (
            "import time\nfrom pathlib import Path\nprint('ok', flush=True)\n"
            "while not Path('finish-build').exists(): time.sleep(.03)\n"
            "Path('built').open('a').write('run\\n')\n"
        )
        return "build", "start_job", {"argv": [PYTHON, "-c", code], "label": "Build", "timeout_seconds": 30}

    model.answer = answer
    editor = EditorClient(workspace)
    start = connect(editor) if not interrupted else acp.spawn_agent_process(
        editor, PYTHON, "-c", _CUT, *command[1:], "acp", cwd=workspace, env=env, use_unstable_protocol=True,
    )
    async with start as (connection, process):
        session = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session, "Please run the build in the background."))
        if interrupted:
            try:
                await asyncio.to_thread(until, (workspace / "job-admitted").exists)
                process.kill()
                await process.wait()
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        else:
            assert (await work).stop_reason == "end_turn"
    assert len(editor.permissions) == 1 and editor.permissions[0].title == "start_job"
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace, session)
    later = EditorClient(workspace)
    try:
        async with connect(later) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            if interrupted:
                assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
        available = await asyncio.to_thread(jobs.list)
        job, = returned
        assert job["owner"] == session
        assert [row["id"] for row in available] == [job["job_id"]]
        assert available[0]["state"] in ("queued", "running")
    finally:
        await asyncio.to_thread((workspace / "finish-build").touch)
    assert not later.permissions
    resolved = await asyncio.to_thread(settled, jobs, job["job_id"])
    assert resolved["returncode"] == 0
    assert (workspace / "built").read_bytes() == b"run\n"
    assert (await asyncio.to_thread(jobs.read, job["job_id"], "stdout", 0, 100))[1] == b"ok\n"
