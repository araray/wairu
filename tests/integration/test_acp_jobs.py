"""Drive approval, detached launch and interrupted replay through the ACP CLI."""

import asyncio
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    _turn,
    _wait_for_cut,
    acp,
)
from tests.integration.test_process_jobs import PYTHON, settled, until
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import operator_parent
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link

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

_TERMINAL_CUT = """
import asyncio, os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions import job_terminal
original = CodingReceipts.add_call
mode = os.environ['WAIRU_TEST_TERMINAL_CUT']
if mode == 'legacy-type-pty':
    job_terminal.supports_terminal_dispatch_receipt = lambda *_: False
async def cut(self, kind, step, wire_id, **body):
    if mode == 'before-type-pty' and kind == 'effect.started' and wire_id == 'type-pty':
        assert 'terminal_control' in body['proof']
        await original(self, kind, step, wire_id, **body)
        Path('terminal-cut').touch()
        await asyncio.Event().wait()
    if kind == 'tool.result' and wire_id == mode.removeprefix('legacy-'):
        assert body['result']['success']
        Path('terminal-cut').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""

_LEGACY_JOB_CATALOG = """
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
def previous_catalog(self, current_catalog=ProcessJobsPlugin.get_tools):
    return [tool for tool in current_catalog(self) if tool.name not in ('wait_jobs', 'start_code_index')]
ProcessJobsPlugin.get_tools = previous_catalog
"""

_PRE_TERMINAL_CATALOG = """
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
from wairu.sessions.process_jobs import TERMINAL_TOOLS
def previous_terminal_catalog(self, current_catalog=ProcessJobsPlugin.get_tools):
    return [tool for tool in current_catalog(self) if tool.name not in TERMINAL_TOOLS]
ProcessJobsPlugin.get_tools = previous_terminal_catalog
"""

_PRE_SWARM_WAIT_CATALOG = """
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
from wairu.sessions.process_jobs import SWARM_JOB_APPROVAL_TOOLS
def previous_swarm_wait_catalog(self, current_catalog=ProcessJobsPlugin.get_tools):
    return [tool for tool in current_catalog(self) if tool.name not in {*SWARM_JOB_APPROVAL_TOOLS, 'wait_swarm'}]
ProcessJobsPlugin.get_tools = previous_swarm_wait_catalog
"""

_PRE_MIXED_SWARM_CATALOG = """
from dataclasses import replace
from wairu.plugins.builtin.jobs import PRE_MIXED_SWARM_DESCRIPTION, ProcessJobsPlugin
def previous_review_catalog(self, current_catalog=ProcessJobsPlugin.get_tools):
    return [replace(tool, description=PRE_MIXED_SWARM_DESCRIPTION,
                    parameters={k:v for k,v in tool.parameters.items() if k not in ('resume_agent_ids', 'role', 'member_roles')})
            if tool.name == 'start_swarm_review' else tool for tool in current_catalog(self)]
ProcessJobsPlugin.get_tools = previous_review_catalog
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

_INDEX_APPROVED = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    if kind == 'effect.started' and wire_id == 'build':
        Path('job-admitted').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""

_SWARM_APPROVED = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'effect.started' and wire_id == 'build':
        Path('job-admitted').touch()
        await asyncio.Event().wait()
CodingReceipts.add_call = cut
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
async def observe(jobs, job_ids, wait_seconds, *, mode, steering_pending=None):
    Path('observed-wait-seconds').write_text(str(wait_seconds))
    return await original_wait(jobs, job_ids, wait_seconds, mode=mode, steering_pending=steering_pending)
async def reached(self, kind, step, wire_id, **body):
    await original_add(self, kind, step, wire_id, **body)
    if wire_id != 'first-wait':
        return
    cut = os.environ.get('WAIRU_TEST_WAIT_CUT')
    if kind == 'effect.started':
        Path('wait-admitted').touch()
        if cut == '1':
            await asyncio.Event().wait()
    if kind == 'tool.result' and cut == 'after-result':
        assert body['result']['result']['interrupted'] == 'steering'
        Path('wait-result').touch()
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
        batch, digest = uuid4().hex, "c" * 64
        job = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", "print('build log'); raise SystemExit(3)"],
                                       label="Build docs", swarm_review={"batch": batch, "sha256": digest}))["job_id"]
        await asyncio.wait_for(informed.background_notice.wait(), timeout=10)
        observed = [(sid, item) for sid, item in informed.updates if item.session_update == "notice"]
        [(destination, notice)] = observed
        assert destination == session
        assert notice.title == f"Swarm review job interrupted · /tasks · {batch}"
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
        review_stream = {"stream": batch, "workspace": str(workspace), "category": "swarm",
                         "parent": operator_parent(str(workspace))}
        await asyncio.to_thread(
            journal.append, **review_stream, expected_tail=0, command="open", kind="batch.opened",
            body={"operator_submission": {"version": 1, "sha256": digest}, "items": ["one", "two"]},
        )
        informed.background_notice.clear()
        await asyncio.to_thread(
            journal.append, **review_stream, expected_tail=1, command="one", kind="member.result",
            body={"generation": 1, "ordinal": 1, "result": {"ok": True, "summary": "Private finding"}},
        )
        await asyncio.wait_for(informed.background_notice.wait(), timeout=10)
        [review] = [item for sid, item in informed.updates if sid == session and item.session_update == "notice"
                    and "wairu.dev/swarmReviewCompletion" in (item.field_meta or {})]
        receipt = review.field_meta["wairu.dev/swarmReviewCompletion"]
        assert (receipt["job_id"], receipt["batch_id"], receipt["member"], receipt["generation"]) == (job, batch, 1, 1)
        assert "Private finding" not in review.title and "summary" not in receipt
        assert not silent.background_notice.is_set() and not model.requests


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("interrupted", [False, True, "pre-swarm-wait", "old-catalog", "old-catalog-first-reply"])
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
        terminal = {"start_terminal", "send_terminal", "signal_terminal"}
        assert terminal.isdisjoint(names) if interrupted and interrupted != "pre-swarm-wait" else terminal <= names
        assert ("wait_jobs" in names) is not old_catalog
        assert ("start_code_index" in names) is not old_catalog
        assert ("wait_swarm" in names) is not bool(interrupted)
        assert ("start_swarm_review" in names) is not bool(interrupted)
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
    entry = _PRE_SWARM_WAIT_CATALOG
    if interrupted != "pre-swarm-wait":
        entry += _PRE_TERMINAL_CATALOG
    if old_catalog:
        entry += _LEGACY_JOB_CATALOG
    entry += _BEFORE_FIRST_STEP if before_first_step else _CUT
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
@pytest.mark.parametrize("stage", ["after-approval", "before-admission", "after-admission",
                                  "reinstalled-defaults", "changed-defaults"])
async def test_recover_approved_swarm_job_from_the_original_turn(plan_host, stage):
    workspace, connect, model, transport, command, env = plan_host
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    await asyncio.to_thread(profile.write_text, config + '\n[wairu.plugins.jobs]\nenabled=true\n')
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    parent_prompt = "Propose the two read-only checks in the background."
    admissions = []
    workers = []

    def answer(body):
        messages = body["messages"]
        last = messages[-1]["content"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Recover a background review"
        if len(feedback := transport.native_feedback(messages, "build")) == 2:
            admissions.append(json.loads(feedback[1][1]))
            return "The original background review was admitted."
        if last == parent_prompt:
            return "build", "start_swarm_review", {"description": "Review two files", "items": ["one", "two"],
                                                    "prompt_template": "Check {{item}} independently."}
        if isinstance(last, str) and last.startswith("Task: Check "):
            assert parent_prompt not in json.dumps(messages)
            workers.append(last)
            return "Review finished. GOAL_COMPLETE"
        raise ValueError("Unexpected native review fixture request")

    model.answer = answer
    editor = EditorClient(workspace)
    barrier = {"after-approval": _INDEX_APPROVED, "after-admission": _CUT}.get(stage, _SWARM_APPROVED)
    if stage == "before-admission":
        barrier = _PRE_MIXED_SWARM_CATALOG + barrier
    if stage in {"reinstalled-defaults", "changed-defaults"}:
        from wairu.config import get_default_config_path

        defaults = workspace.parent / "previous-defaults.toml"
        packaged = get_default_config_path().read_bytes()
        defaults.write_bytes(packaged + (b"\n# Prior default revision.\n" if stage == "changed-defaults" else b""))
        barrier = ("from pathlib import Path\nimport wairu.config\n"
                   f"wairu.config.get_default_config_path = lambda: Path({str(defaults)!r})\n" + barrier)
    async with acp.spawn_agent_process(
        editor, PYTHON, "-c", barrier, *command[1:], "acp", cwd=workspace, env=env, use_unstable_protocol=True,
    ) as (connection, process):
        session = await _new(connection, workspace)
        jobs = ProcessJobs(journal, workspace, session)
        work = asyncio.create_task(_prompt(connection, session, parent_prompt))
        try:
            await asyncio.to_thread(until, (workspace / "job-admitted").exists)
            before = await asyncio.to_thread(jobs.list)
            assert len(before) == (stage == "after-admission")
            assert not admissions
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    assert [request.title for request in editor.permissions] == ["start_swarm_review"]
    successor = EditorClient(workspace)
    async with connect(successor) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
    assert not successor.permissions
    [admission] = admissions
    [job] = await asyncio.to_thread(jobs.list)
    assert job["id"] == admission["job_id"] and job["swarm_batch"] == admission["batch_id"]
    if before:
        assert before[0]["id"] == job["id"] and before[0]["created"] == job["created"]
    if stage == "changed-defaults":
        assert (await asyncio.to_thread(settled, jobs, job["id"]))["returncode"] != 0
        _, error = await asyncio.to_thread(jobs.read, job["id"], "stderr", 0, 4096)
        assert b"profile changed after approval" in error
        assert not workers and not journal.streams(str(workspace), "swarm")
        return
    assert (await asyncio.to_thread(settled, jobs, job["id"]))["returncode"] == 0
    roster = read_swarm(journal, str(workspace), admission["batch_id"])
    assert roster["generation"] == 1 and [row["state"] for row in roster["members"]] == ["completed"] * 2
    assert sorted(workers) == ["Task: Check one independently.", "Task: Check two independently."]


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("cut", [None, "open-pty", "type-pty", "interrupt-pty", "before-type-pty", "legacy-type-pty"])
async def test_native_terminal_approval_input_and_restart(plan_host, cut):
    workspace, connect, model, transport, command, env = plan_host
    config = Path(command[-1])
    profile = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, profile + "\n[wairu.plugins.jobs]\nenabled=true\n")
    argv = [PYTHON, "-c", (
        "import signal,sys,termios\nfrom pathlib import Path\n"
        "def interrupt(*_):\n print('interrupted', flush=True)\n raise SystemExit(4)\n"
        "signal.signal(signal.SIGINT, interrupt)\n"
        "flags=termios.tcgetattr(0); flags[3] &= ~termios.ECHO; termios.tcsetattr(0,termios.TCSANOW,flags)\n"
        "print('ready', flush=True)\n"
        "for line in sys.stdin:\n"
        " with Path('typed').open('ab') as log: log.write(line.encode('utf-8'))\n"
        " print('line received', flush=True)\n"
    )]
    text = "fixture λ\n"
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Terminal fixture"
        def result(call):
            if exchange := transport.native_feedback(messages, call):
                assert len(exchange) == 2 and exchange[1][0] == "reply"
                return json.loads(exchange[1][1])
            return None

        if receipt := result("interrupt-pty"):
            returned.append(receipt)
            return "The terminal was interrupted."
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert {"start_job", "start_terminal", "read_job", "send_terminal", "signal_terminal", "wait_jobs"} <= names
        start = result("open-pty")
        if not start:
            return "open-pty", "start_terminal", {"argv": argv, "label": "Local terminal", "timeout_seconds": 90}
        job = start["job_id"]
        assert start["terminal"] == "pty"
        if output := result("after-input"):
            assert "line received\r\n" in output["text"]
            return "interrupt-pty", "signal_terminal", {"job_id": job, "signal": "interrupt"}
        if receipt := result("type-pty"):
            assert receipt == {"job_id": job, "sent_bytes": len(text.encode())}
            return "after-input", "read_job", {"job_id": job, "offset": len(b"ready\r\n"), "wait_seconds": 5}
        if ready := result("read-pty"):
            assert ready["text"] == "ready\r\n" and ready["job"]["terminal"] == "pty"
            return "type-pty", "send_terminal", {"job_id": job, "text": text}
        return "read-pty", "read_job", {"job_id": job, "wait_seconds": 5}

    model.answer = answer
    editor = EditorClient(workspace)
    start = connect(editor) if cut is None else acp.spawn_agent_process(
        editor, PYTHON, "-c", _TERMINAL_CUT, *command[1:], "acp", cwd=workspace,
        env={**env, "WAIRU_TEST_TERMINAL_CUT": cut}, use_unstable_protocol=True,
    )
    async with start as (connection, process):
        session = await _new(connection, workspace)
        if cut is None:
            assert (await _prompt(connection, session, "Use the interactive terminal.")).stop_reason == "end_turn"
        else:
            work = asyncio.create_task(_prompt(connection, session, "Use the interactive terminal.", timeout=45))
            try:
                await _wait_for_cut(work, workspace / "terminal-cut", timeout=40)
                process.kill()
                await process.wait()
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace, session)
    [admitted] = await asyncio.to_thread(jobs.list)
    job = admitted["id"]
    try:
        approvals = [permission.title for permission in editor.permissions]
        unconfirmed = cut in {"before-type-pty", "legacy-type-pty"}
        assert approvals == {
            None: ["start_terminal", "send_terminal", "signal_terminal"],
            "open-pty": ["start_terminal"],
            "type-pty": ["start_terminal", "send_terminal"],
            "interrupt-pty": ["start_terminal", "send_terminal", "signal_terminal"],
            "before-type-pty": ["start_terminal", "send_terminal"],
            "legacy-type-pty": ["start_terminal", "send_terminal"],
        }[cut]
        if cut in {"type-pty", "before-type-pty"}:
            from wairu.sessions.job_terminal import dispatch_recorded_terminal_control
            from wairu.sessions.process_jobs import JobError, terminal_control_digest

            turn = _turn(workspace, session)
            [proof] = [row["proof"] for row in turn.effects.values() if "terminal_control" in (row.get("proof") or {})]
            call = {"name": "send_terminal", "arguments": {"job_id": job, "text": text}}
            if cut == "type-pty":
                assert await asyncio.to_thread(jobs.terminal_dispatch_acknowledged, proof)
                await asyncio.to_thread(dispatch_recorded_terminal_control, jobs, call, proof)
                changed = {**call, "arguments": {"job_id": job, "text": "duplicate with changed text\n"}}
                conflicting = {**proof, "request_sha256": terminal_control_digest(changed["name"], changed["arguments"])}
                with pytest.raises(JobError):
                    await asyncio.to_thread(dispatch_recorded_terminal_control, jobs, changed, conflicting)
            else:
                # Model the supervisor's durable admission whose I/O outcome is unknown.
                assert await asyncio.to_thread(
                    jobs.begin_terminal_dispatch, job, proof["terminal_control"], proof["request_sha256"],
                )
                with pytest.raises(JobError):
                    await asyncio.to_thread(dispatch_recorded_terminal_control, jobs, call, proof)
        later = EditorClient(workspace)
        if cut:
            traces = workspace / "terminal-traces"
            traces.mkdir()
            async with acp.spawn_agent_process(
                later, *command, "acp", "--trace-dir", str(traces), cwd=workspace,
                env=env, use_unstable_protocol=True,
            ) as (connection, _):
                await _initialize(connection)
                await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                request_count = len(model.requests)
                assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
                if unconfirmed:
                    assert len(model.requests) == request_count
                    assert "may already have been delivered" in _messages(later, "agent_message_chunk")
                    assert not later.permissions
                    assert not returned
                else:
                    assert [permission.title for permission in later.permissions] == {
                        "open-pty": ["send_terminal", "signal_terminal"],
                        "type-pty": ["signal_terminal"],
                        "interrupt-pty": [],
                    }[cut]
                    turn = _turn(workspace, session)
                    [capture] = traces.glob("*.jsonl")
                    trace = await asyncio.to_thread(inspect_trace, capture)
                    [link] = [link for link in trace["effect_links"] if link["kind"] == "effect.reconciled"]
                    detail = await asyncio.to_thread(inspect_effect_link, journal, str(workspace), turn.id, link)
                    assert detail["disposition"] == (
                        "Saved terminal admission reused" if cut == "open-pty" else "Saved terminal dispatch reused"
                    )
        op = next(permission for permission in [*editor.permissions, *later.permissions] if permission.title == "send_terminal")
        assert json.loads(op.content[0].content.text) == {"job_id": job, "text": text}
        if cut == "before-type-pty":
            assert not (workspace / "typed").exists()
        else:
            await asyncio.to_thread(until, (workspace / "typed").exists)
            assert (workspace / "typed").read_bytes() == text.encode()
        assert [row["id"] for row in await asyncio.to_thread(jobs.list)] == [job]
        if not unconfirmed:
            updates = [*editor.updates, *later.updates]
            assert any(
                (getattr(update, "field_meta", None) or {}).get("wairu.dev/job") == {"id": job, "terminal": "pty"}
                for _, update in updates
            )
            assert returned == [{"job_id": job, "signal": "interrupt"}]
            exit_state = await asyncio.to_thread(settled, jobs, job)
            assert exit_state["state"] == "exited" and exit_state["returncode"] == 4
            assert (await asyncio.to_thread(jobs.read, job, "stdout", 0, 200))[1].endswith(b"interrupted\r\n")
    finally:
        await asyncio.to_thread(jobs.stop, job)
        await asyncio.to_thread(settled, jobs, job)


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize(("cut", "keyword_only"), [
    ("after_admission", False), ("after_approval", False), ("after_admission", True),
], ids=["admitted-vector", "approved-vector", "admitted-keyword"])
async def test_approved_code_index_job_is_adopted_once_after_editor_restart(plan_host, cut, keyword_only):
    pytest.importorskip("semantiscan.api")
    if not keyword_only:
        pytest.importorskip("chromadb")
    workspace, connect, model, transport, command, env = plan_host
    target = workspace / "index source"
    await asyncio.to_thread(target.mkdir)
    selected = workspace / "selected"
    await asyncio.to_thread(selected.symlink_to, target, target_is_directory=True)
    await asyncio.to_thread((workspace / ".git").mkdir)
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    if keyword_only:
        await asyncio.to_thread((target / "sample.py").write_text, "def verifiedIndex(): return 1\n")
    else:
        config = config.replace('[storage.vector]\ntype=""', '[storage.vector]\ntype="chromadb"')
    await asyncio.to_thread(profile.write_text,
                            config + '\n[wairu.plugins.jobs]\nenabled=true\n[wairu.plugins.semantiscan]\ncollection="review"\n')
    returned = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Index rebuild fixture"
        if feedback := transport.native_feedback(messages, "build"):
            returned.append(json.loads(feedback[1][1]))
            return "The background index was admitted."
        assert {"start_code_index", "search_code", "read_job", "wait_jobs"}.issubset(
            row["function"]["name"] for row in body["tools"]
        )
        return "build", "start_code_index", {
            "target_path": "selected",
            **({"keyword_only": True} if keyword_only else {}),
        }

    model.answer = answer
    editor = EditorClient(workspace)
    async with acp.spawn_agent_process(
        editor, PYTHON, "-c", _CUT if cut == "after_admission" else _INDEX_APPROVED,
        *command[1:], "acp", cwd=workspace, env=env,
        use_unstable_protocol=True,
    ) as (connection, process):
        session = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session, "Index the source in the background."))
        try:
            await asyncio.to_thread(until, (workspace / "job-admitted").exists)
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    [review] = editor.permissions
    assert review.title == "start_code_index"
    assert str(target) in review.content[0].content.text and '"collection": "review"' in review.content[0].content.text
    if keyword_only:
        assert '"keyword_only": true' in review.content[0].content.text
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace, session)
    if cut == "after_approval":
        replacement = workspace / "different"
        await asyncio.to_thread(replacement.mkdir)
        await asyncio.to_thread(selected.unlink)
        await asyncio.to_thread(selected.symlink_to, replacement, target_is_directory=True)
        later = EditorClient(workspace)
        async with connect(later) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            with pytest.raises(acp.RequestError) as refused:
                await _prompt(connection, session, "resume")
            assert refused.value.data["state"] == "approval_changed"
        assert not later.permissions and not returned
        assert await asyncio.to_thread(jobs.list) == []
        return
    [admitted] = await asyncio.to_thread(jobs.list)
    later = EditorClient(workspace)
    async with connect(later) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
    [result] = returned
    assert result == {"job_id": admitted["id"], "label": "Code index · review", "owner": session}
    assert not later.permissions
    assert [row["id"] for row in await asyncio.to_thread(jobs.list)] == [admitted["id"]]
    assert (await asyncio.to_thread(settled, jobs, admitted["id"]))["returncode"] == 0
    _, output = await asyncio.to_thread(jobs.read, admitted["id"], "stdout", 0, 8000)
    build = json.loads(output.splitlines()[-1])
    assert (build["event"], build["status"], build["collection"]) == ("index.finished", "success", "review")
    if keyword_only:
        assert build["vector_index"] is False and build["chunks_stored"] == 1 and build["chunks_embedded"] == 0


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


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("restart", [False, True], ids=["live", "after-wait-result"])
async def test_attached_steering_interrupts_only_the_native_wait(plan_host, restart):
    workspace, connect, model, transport, command, env = plan_host
    profile = Path(command[-1])
    config = await asyncio.to_thread(profile.read_text)
    config = config.replace("[wairu.protocol]\n", "[wairu.protocol]\naccept_attached_prompts=true\n", 1)
    await asyncio.to_thread(profile.write_text, config + "\n[wairu.plugins.jobs]\nenabled=true\n")
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    host = HostService(journal, str(workspace))
    release = workspace / "release"
    traces = workspace / "traces"
    await asyncio.to_thread(traces.mkdir)
    guidance = "Leave the build running and tell me its current state."
    observed = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Steer a waiting build"
        if exchange := transport.native_feedback(messages, "first-wait"):
            feedback = [message for message in messages if message["role"] == "tool"]
            assert [message["tool_call_id"] for message in feedback] == ["first-wait", "sibling"]
            report = json.loads(exchange[1][1])
            assert report["interrupted"] == "steering" and not report["timed_out"]
            [row] = report["jobs"]
            assert row["id"] == job and row["state"] in ACTIVE_JOB_STATES and row["returncode"] is None
            assert sum(json.dumps(message).count(guidance) for message in messages) == 1
            observed.append(report)
            return "The build is still running."
        return [("first-wait", "wait_jobs", {"job_ids": [job]}), ("sibling", "list_jobs", {})]

    model.answer = answer
    editor = EditorClient(workspace)
    entry = acp.spawn_agent_process(
        editor, PYTHON, "-c", _WAIT_PROBE, *command[1:], "acp", "--trace-dir", str(traces), cwd=workspace,
        env={**env, "WAIRU_TEST_WAIT_CUT": "after-result" if restart else "0"}, use_unstable_protocol=True,
    )
    try:
        async with entry as (connection, process):
            session = await _new(connection, workspace)
            jobs = ProcessJobs(journal, workspace, session)
            code = "import time\nfrom pathlib import Path\nwhile not Path('release').exists(): time.sleep(.025)"
            job = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", code]))["job_id"]
            work = asyncio.create_task(_prompt(connection, session, "Wait for my build."))
            try:
                async with asyncio.timeout(15):
                    while not (workspace / "observed-wait-seconds").exists():
                        assert not work.done(), work.result()
                        await asyncio.sleep(0.025)
                original = await asyncio.to_thread(_turn, workspace, session)
                assert original.attached_steering and not original.results
                identity = {"turn_id": original.id, "command_id": uuid4().hex}
                receipt = await asyncio.to_thread(host.call, "turn.steer", {**identity, "at": original.tail, "text": guidance})
                assert receipt["state"] == "queued"
                if restart:
                    await asyncio.to_thread(until, (workspace / "wait-result").exists)
                    partial = await asyncio.to_thread(_turn, workspace, session)
                    assert list(partial.results) == [original.call_key(0, "first-wait")] and not observed
                    process.kill()
                    await process.wait()
                else:
                    assert (await work).stop_reason == "end_turn"
            finally:
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        if restart:
            resumed = EditorClient(workspace)
            async with connect(resumed) as (connection, _):
                await _initialize(connection)
                await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
            assert not resumed.permissions
        [report] = observed
        committed = await asyncio.to_thread(_turn, workspace, session)
        key = committed.call_key(0, "first-wait")
        assert committed.effect_sequences[key] == original.effect_sequences[key]
        assert committed.results[key]["result"]["result"] == report
        if restart:
            assert committed.result_sequences[key] == partial.result_sequences[key]
        else:
            [capture] = traces.glob("*.jsonl")
            trace = await asyncio.to_thread(inspect_trace, capture)
            [link] = [link for link in trace["effect_links"] if link["journal_seq"] == committed.result_sequences[key]]
            detail = await asyncio.to_thread(inspect_effect_link, journal, str(workspace), committed.id, link)
            assert detail["disposition"] == "Job wait interrupted by steering"
        delivered = await asyncio.to_thread(host.call, "turn.steer.status", identity)
        assert delivered["state"] == "delivered" and delivered["step"] == 1
        assert (await asyncio.to_thread(jobs.inspect, job))["state"] in ACTIVE_JOB_STATES
    finally:
        await asyncio.to_thread(release.touch)
    assert (await asyncio.to_thread(settled, jobs, job))["returncode"] == 0
