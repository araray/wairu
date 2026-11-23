"""Drive approval, detached launch and interrupted replay through the ACP CLI."""

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import EditorClient, _initialize, _new, _prompt, _turn, acp
from tests.integration.test_process_jobs import PYTHON, settled, until
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs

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

_LEGACY_JOB_CATALOG = """
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
current_catalog = ProcessJobsPlugin.get_tools
def previous_catalog(self):
    return [tool for tool in current_catalog(self) if tool.name != 'wait_jobs']
ProcessJobsPlugin.get_tools = previous_catalog
"""

_BEFORE_FIRST_STEP = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add
async def cut(self, kind, key, **body):
    if kind == 'attempt.settled' and body['step'] == 0:
        Path('job-admitted').touch()
        await asyncio.Event().wait()
    await original(self, kind, key, **body)
CodingReceipts.add = cut
main()
"""

_WAIT_PROBE = """
import asyncio, os
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins.builtin import jobs
from wairu.sessions.coding_receipts import CodingReceipts
original_wait = jobs.wait_for_jobs
original_add = CodingReceipts.add_call
async def observe(jobs, job_ids, wait_seconds, *, mode):
    Path('observed-wait-seconds').write_text(str(wait_seconds))
    return await original_wait(jobs, job_ids, wait_seconds, mode=mode)
async def reached(self, kind, step, wire_id, **body):
    await original_add(self, kind, step, wire_id, **body)
    if kind == 'effect.started' and wire_id == 'first-wait':
        Path('wait-admitted').touch()
        if os.environ.get('WAIRU_TEST_WAIT_CUT') == '1':
            await asyncio.Event().wait()
jobs.wait_for_jobs = observe
CodingReceipts.add_call = reached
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
@pytest.mark.parametrize("interrupted", [False, True, "old-catalog", "old-catalog-first-reply"])
async def test_native_job_approval_and_receipt_survive_agent_restart(plan_host, interrupted):
    workspace, connect, model, transport, command, env = plan_host
    config = Path(command[-1])
    old = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, old + '\n[wairu.plugins.jobs]\nenabled=true\n')
    old_catalog = interrupted in ("old-catalog", "old-catalog-first-reply")
    before_first_step = interrupted == "old-catalog-first-reply"
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Detached build fixture"
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert ("wait_jobs" in names) is not old_catalog
        if feedback := transport.native_feedback(messages, "build"):
            returned.append(json.loads(feedback[1][1]))
            return "The build is running independently."
        assert {"start_job", "list_jobs", "stop_job", "read_job"}.issubset(names)
        code = (
            "import time\nfrom pathlib import Path\nprint('ok', flush=True)\n"
            "while not Path('finish-build').exists(): time.sleep(.03)\n"
            "Path('built').open('a').write('run\\n')\n"
        )
        return "build", "start_job", {"argv": [PYTHON, "-c", code], "label": "Build", "timeout_seconds": 30}

    model.answer = answer
    editor = EditorClient(workspace)
    entry = (_LEGACY_JOB_CATALOG if old_catalog else "") + (_BEFORE_FIRST_STEP if before_first_step else _CUT)
    start = connect(editor) if not interrupted else acp.spawn_agent_process(
        editor, PYTHON, "-c", entry, *command[1:], "acp", cwd=workspace, env=env, use_unstable_protocol=True,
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
    assert [request.title for request in editor.permissions] == ([] if before_first_step else ["start_job"])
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
    assert [request.title for request in later.permissions] == (["start_job"] if before_first_step else [])
    resolved = await asyncio.to_thread(settled, jobs, job["job_id"])
    assert resolved["returncode"] == 0
    assert (workspace / "built").read_bytes() == b"run\n"
    assert (await asyncio.to_thread(jobs.read, job["job_id"], "stdout", 0, 100))[1] == b"ok\n"


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("action", ["wait", "recover", "cancel"])
async def test_native_wait_respects_scope_and_deadline(plan_host, action):
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    await asyncio.to_thread(profile.write_text, config + "\n[wairu.plugins.jobs]\nenabled=true\n")
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    slow_release, fast_release = (workspace / name for name in ("slow.release", "fast.release"))
    code = ("import sys,time\nfrom pathlib import Path\n"
            "while not Path(sys.argv[1]).exists(): time.sleep(.025)\nraise SystemExit(int(sys.argv[2]))")
    observed = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Native wait fixture"
        if feedback := transport.native_feedback(messages, "foreign-wait"):
            assert json.loads(feedback[1][1]) == {"error": "Unknown local job in this scope"}
            return "Inspected the named jobs."
        if feedback := transport.native_feedback(messages, "all-wait"):
            report = json.loads(feedback[1][1])
            assert report["timed_out"] and [row["id"] for row in report["jobs"]] == [slow, fast]
            assert report["jobs"][0]["state"] in ACTIVE_JOB_STATES
            return "foreign-wait", "wait_jobs", {"job_ids": [fast, foreign], "wait_seconds": 0}
        if feedback := transport.native_feedback(messages, "first-wait"):
            observed.append(json.loads(feedback[1][1]))
            if action == "wait":
                return "all-wait", "wait_jobs", {"job_ids": [slow, fast], "wait_seconds": 0}
            return "The original wait expired."
        return "first-wait", "wait_jobs", {"job_ids": [slow, fast], "mode": "any", "wait_seconds": 6}

    def connect(editor, *, cut=False):
        return acp.spawn_agent_process(
            editor, PYTHON, "-c", _WAIT_PROBE, *command[1:], "acp", cwd=workspace,
            env={**env, "WAIRU_TEST_WAIT_CUT": "1" if cut else "0"}, use_unstable_protocol=True,
        )

    model.answer = answer
    editor = EditorClient(workspace)
    foreign_jobs = ProcessJobs(journal, workspace, "other-session")
    try:
        async with connect(editor, cut=action == "recover") as (connection, process):
            session = await _new(connection, workspace)
            jobs = ProcessJobs(journal, workspace, session)
            slow = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", code, slow_release.name, "0"]))["job_id"]
            fast = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", code, fast_release.name, "7"]))["job_id"]
            foreign = (await asyncio.to_thread(foreign_jobs.start, [PYTHON, "-c", "pass"]))["job_id"]
            work = asyncio.create_task(_prompt(connection, session, "Wait for the build jobs."))
            try:
                await asyncio.to_thread(until, (workspace / "wait-admitted").exists)
                original = await asyncio.to_thread(_turn, workspace, session)
                key = original.call_key(0, "first-wait")
                deadline = original.effects[key]["proof"]["job_wait_until"]
                assert not original.results and not editor.permissions
                if action == "recover":
                    process.kill()
                    await process.wait()
                elif action == "cancel":
                    await connection.cancel(session_id=session)
                    assert (await work).stop_reason == "cancelled" and not observed
                else:
                    await asyncio.to_thread(fast_release.touch)
                    assert (await work).stop_reason == "end_turn"
            finally:
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        if action == "recover":
            await asyncio.to_thread(until, lambda: time.time() >= deadline)
            resumed = EditorClient(workspace)
            async with connect(resumed) as (connection, _):
                await _initialize(connection)
                await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
            actual_wait = await asyncio.to_thread((workspace / "observed-wait-seconds").read_text)
            assert float(actual_wait) == 0 and not resumed.permissions
            final = await asyncio.to_thread(_turn, workspace, session)
            assert final.effect_sequences == original.effect_sequences and list(final.results) == [key]
        assert (await asyncio.to_thread(jobs.inspect, slow))["state"] in ACTIVE_JOB_STATES
        if action != "cancel":
            [report] = observed
            assert [row["id"] for row in report["jobs"]] == [slow, fast]
            assert report["timed_out"] is (action == "recover")
            if action == "wait":
                assert report["jobs"][1]["returncode"] == 7
        if action != "wait":
            assert (await asyncio.to_thread(jobs.inspect, fast))["state"] in ACTIVE_JOB_STATES
    finally:
        await asyncio.to_thread(slow_release.touch)
        await asyncio.to_thread(fast_release.touch)
    results = await asyncio.gather(*(asyncio.to_thread(settled, jobs, job) for job in (slow, fast)))
    assert [row["returncode"] for row in results] == [0, 7]
