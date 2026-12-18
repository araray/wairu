"""Bind a reviewed plan to actual Git verifier receipts across clients."""

import asyncio
import json
import os
import signal
import socket
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from uuid import uuid4

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    acp,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_managed_worktrees import approval_args, git, write_commit
from tests.integration.test_reviewed_plan import DRAFT
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.host.protocol import HostError
from wairu.sessions.goal_rounds import prepare_round
from wairu.sessions.goal_run_requests import next_goal_run
from wairu.sessions.journal import SessionJournal
from wairu.sessions.verified_goals import read_verified_goal

_VERIFIER = """\
import json
import os
import sys
import time
from pathlib import Path

state, entered = map(Path, sys.argv[1:])
with entered.open("a") as log:
    log.write("checked\\n")
while state.read_text() == "hold":
    time.sleep(0.02)
passed = state.read_text() == "pass" and Path("answer.py").read_text() == "value = 2\\n"
if report := os.getenv("WAIRU_VERIFIER_REPORT"):
    if state.read_text() != "missing":
        Path(report).write_text(json.dumps({"version": 1, "counters": {"tests_passed": int(passed)}}))
assert passed or state.read_text() == "missing", "Expected value 2, authorization: Bearer sk-test-fixture-only-for-redaction"
"""


@pytest.fixture
def candidate(plan_host, request):
    workspace, _, _, transport, command, env = plan_host
    git(workspace, "init", "-q", "-b", "main")
    git(workspace, "config", "user.name", "Goal Fixture")
    git(workspace, "config", "user.email", "goal@example.invalid")
    (workspace / "check.py").write_text(_VERIFIER)
    mode = getattr(request, "param", None)
    if mode in {"masked", "clipped"}:
        summary = '    print("============== 1 failed in 0.02s ==============")\n'
        if mode == "clipped":
            summary = (
                '    print("Preparing packages: " + "x" * 5000)\n'
                '    print("FAIL\texample.test/failed\t0.002s")\n'
                '    for index in range(420):\n'
                '        print(f"ok\texample.test/candidate/verification/package{index}\t0.002s")\n'
                '    print("FAIL")\n'
            )
        (workspace / "check.py").write_text(_VERIFIER.replace(
            'assert passed or state.read_text() == "missing",',
            'if not passed and state.read_text() != "missing":\n' + summary + '    print("AssertionError:",',
        ).rstrip() + ', file=sys.stderr)\n')
    if mode == "pipeline":
        from shutil import which

        if os.name != "posix" or not all(which(binary) for binary in ("sh", "tee", "tail")):
            pytest.skip("requires a POSIX test pipeline")
        (workspace / "check.py").write_text(
            "import unittest\nfrom pathlib import Path\n"
            "class GoalTest(unittest.TestCase):\n"
            "    def test_candidate(self):\n"
            f"        with Path({str(workspace.parent / 'entered')!r}).open('a') as log: print('checked', file=log)\n"
            "        self.assertEqual(Path('answer.py').read_text(), 'value = 2\\n')\n"
        )
    tracked = ["answer.py", "check.py"]
    if mode == "compaction":
        (workspace / "answer.py").write_text("value = 1\n# candidate note\n")
        (workspace / "reference.txt").write_text("Reference details for compaction. " * 550 + "\n")
        tracked.append("reference.txt")
    git(workspace, "add", "--", *tracked)
    git(workspace, "commit", "-qm", "base")

    state, entered = workspace.parent / "state", workspace.parent / "entered"
    state.write_text("pass")
    profile = workspace.parent / "profile.toml"
    checks = [
        ("syntax", [sys.executable, "-c", "compile(open('answer.py').read(), 'answer.py', 'exec')"]),
        ("behavior", [sys.executable, "check.py", str(state), str(entered)]),
    ]
    if mode == "pipeline":
        from shlex import quote

        script = f"{quote(sys.executable)} -B -m unittest check 2>&1 | tee result.log | tail -n 1"
        checks[1] = ("behavior", [which("sh"), "-c", script])
    if mode == "independent-check":
        gate = workspace.parent / "smoke-state"
        gate.write_text("pass")
        checks.append(("smoke", [sys.executable, "-c",
                                 "from pathlib import Path; import sys; assert Path(sys.argv[1]).read_text() == 'pass'", str(gate)]))
    profile.write_text("version = 1\n" + "".join(
        f'\n[[checks]]\nname = "{name}"\nargv = {json.dumps(argv)}\ntimeout_seconds = 30\n'
        + ('report = "counters-v1"\ngoal_feedback = "diagnostics"\n'
           if mode in ("diagnostics", "baseline", "compaction", "masked", "clipped") and name == "behavior" else "")
        + ('goal_baseline = true\n' if mode in ("baseline", "compaction") and name == "behavior" else "")
        for name, argv in checks
    ))

    def cli(*args, code=0):
        status, expired, output, errors = transport.invoke(
            Path(command[0]), [*command[1:], *map(str, args)], env, workspace, 30,
        )
        assert not expired and status == code, (output + errors).decode(errors="replace")
        if status in (0, 1):
            assert output, errors.decode(errors="replace")
            return json.loads(output)
        return errors.decode()

    checkout = workspace.parent / "candidate"
    assignment = cli("worktree", "create", checkout, "--target", "main", "--owns", "answer.py",
                     "--verifier-profile", profile)
    return cli, assignment, checkout, state, entered


async def _track_goal(plan_host, assignment, *, check_model_claim=False):
    workspace, connect, model, transport, _, _ = plan_host
    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Goal receipts fixture"
        if any(row["function"]["name"] == "submit_plan" for row in body.get("tools", [])):
            if not transport.native_feedback(messages, "plan-for-goal"):
                return "plan-for-goal", "submit_plan", {"markdown": DRAFT}
            return "The plan is ready for review."
        return "The goal is complete. GOAL_COMPLETE"

    model.answer = answer
    async with connect(EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, "/plan on")
        proposed = (await _prompt(connection, session_id, "Plan a verified change.")).field_meta["wairu.dev/plan"]
        revision, digest = proposed["revision"], proposed["digest"]
        with pytest.raises(acp.RequestError):
            await _prompt(connection, session_id, f"/goal track {assignment['assignment']} {revision} {digest}")
        await _prompt(connection, session_id, f"/plan accept {revision} {digest}")
        tracked = (await _prompt(connection, session_id, f"/goal track {assignment['assignment']} {revision} {digest}"))
        goal = tracked.field_meta["wairu.dev/goal"]
        assert goal["state"] == "active" and goal["criteria"] == ["syntax", "behavior"]
        assert goal["plan"]["digest"] == digest
        if check_model_claim:
            # A provider's completion claim leaves the durable goal untouched.
            await _prompt(connection, session_id, "Report whether the goal is complete.")
            status = await _prompt(connection, session_id, "/goal status")
            assert status.field_meta["wairu.dev/goal"] == goal
    return session_id, goal


def _goal_snapshot(plan_host, session):
    workspace, _, _, _, _, env = plan_host
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    return read_verified_goal(journal, str(workspace), session)


@pytest.mark.skipif(os.name != "posix", reason="inspects tasks in a real AVUI terminal")
@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
async def test_recorded_tasks_reopen_with_exact_criterion_evidence(plan_host, candidate):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    criteria = [{"id": "answer", "description": "The answer returns two.", "checks": ["behavior"]}]
    rows = [{"id": "implement", "content": "Update the answer.", "status": "completed", "criterion_id": "answer"}]
    original = {}
    phase = "write"

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Task fixture"
        catalog = {row["function"]["name"]: row["function"]["parameters"] for row in body.get("tools", [])}
        if "submit_plan" in catalog:
            assert "todo_write" not in catalog
            call = f"plan-{phase}"
            if not transport.native_feedback(messages, call):
                return call, "submit_plan", {"markdown": DRAFT, "criteria": criteria}
            return "Plan ready."
        assert "expected_at" in catalog["todo_write"]["required"]
        read_call = f"read-{phase}"
        feedback = transport.native_feedback(messages, read_call)
        if not feedback:
            return read_call, "todo_read", {}
        view = json.loads(feedback[-1][1])
        if phase == "write":
            assert view["at"] == 0 and view["approved_plan"]["criteria"] == criteria
            original.update(expected_at=0, plan_at=view["approved_plan"]["at"], plan_digest=view["approved_plan"]["digest"], todos=rows)
            published = transport.native_feedback(messages, "publish-tasks")
            if not published:
                return "publish-tasks", "todo_write", original
            assert json.loads(published[-1][1])["at"] == 1
            return "Task recorded."
        assert view["at"] == 1 and view["todos"][0]["criterion"]["state"] == "stale"
        assert view["approved_plan"]["digest"] == original["plan_digest"]
        if not (stale := transport.native_feedback(messages, "old-plan-task")):
            return "old-plan-task", "todo_write", {**original, "expected_at": view["at"]}
        assert "approved plan revision and digest" in stale[-1][1]
        if not (read := transport.native_feedback(messages, "read-after-rejection")):
            return "read-after-rejection", "todo_read", {}
        current = json.loads(read[-1][1])
        assert current["at"] == 1 and current["todos"][0]["criterion"]["state"] == "stale"
        return "The older link remains visible."

    model.answer = answer

    async def approve_plan(connection, session):
        await _prompt(connection, session, "/plan on")
        plan = (await _prompt(connection, session, "Plan the task.")).field_meta["wairu.dev/plan"]
        await _prompt(connection, session, f"/plan accept {plan['revision']} {plan['digest']}")
        return plan

    async with connect(EditorClient(workspace)) as (connection, _):
        session = await _new(connection, workspace)
        plan = await approve_plan(connection, session)
        track = f"/goal track {assignment['assignment']} {plan['revision']} {plan['digest']}"
        goal = (await _prompt(connection, session, track)).field_meta["wairu.dev/goal"]
        response = await _prompt(connection, session, "Record the implementation task.")
        written = response.field_meta["wairu.dev/todos"]
        assert written["at"] == 1 and written["todos"][0]["criterion"]["state"] == "pending"
        assert written["todos"][0]["status"] == "completed"

    head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 2\n")
    await asyncio.to_thread(cli, "worktree", "verify-profile", assignment["assignment"],
                            "--base", assignment["base"], "--head", head)
    complete = await asyncio.to_thread(cli, "goal", "complete", goal["at"], assignment["base"], head, "--session", session)
    assert complete["state"] == "completed"
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        restored = (await _prompt(connection, session, "/todos")).field_meta["wairu.dev/todos"]
        assert restored["at"] == written["at"] and restored["source"] == written["source"]
        assert restored["todos"][0]["criterion"] == complete["criterion_status"][0]
        assert restored == await asyncio.to_thread(cli, "todos", "--session", session)

        phase = "revise"
        await approve_plan(connection, session)
        before = (await _prompt(connection, session, "/todos")).field_meta["wairu.dev/todos"]
        assert before["plan"]["digest"] == before["approved_plan"]["digest"]
        assert before["plan"]["at"] != before["approved_plan"]["at"]
        assert before["todos"][0]["criterion"] == {"id": "answer", "state": "stale"}
        await _prompt(connection, session, "Try the old task link.")
        assert (await _prompt(connection, session, "/todos")).field_meta["wairu.dev/todos"] == before

    def terminal_tasks():
        with Peer([*command, "run", "--engine", "lite", "--record-turns", "--session", session,
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL],
                  {**env, "TERM": "xterm-256color"}, workspace, 25, workspace.parent / "tasks.log") as terminal:
            terminal.terminal(b"Enter sends")
            terminal.send(b"/todos\r")
            terminal.terminal(b"Tasks")
            terminal.terminal(b"criterion answer stale")
            terminal.send(b"/quit\r")
            assert terminal.process.wait(timeout=12) == 0

    await asyncio.to_thread(terminal_tasks)


@pytest.mark.parametrize("candidate", ["independent-check"], indirect=True)
async def test_structured_plan_criteria_follow_exact_candidate_receipts_and_waivers(plan_host, candidate):
    workspace, connect, model, transport, _, _ = plan_host
    cli, assignment, checkout, behavior_state, _ = candidate
    smoke_state = workspace.parent / "smoke-state"
    criteria = [
        {"id": "answer", "description": "The result returns exactly two.", "checks": ["syntax", "behavior"]},
        {"id": "readable", "description": "The updated file compiles.", "checks": ["syntax"]},
    ]
    draft = [{**criteria[0], "checks": ["syntax"]}, criteria[1]]
    selected = draft
    mapping = "answer · The result returns exactly two. · checks syntax, behavior"

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Criterion approval fixture"
        tools = {row["function"]["name"]: row["function"] for row in body["tools"]}
        if "submit_plan" in tools:
            assert "criteria" in tools["submit_plan"]["parameters"]["properties"]
            call = "criteria-draft" if selected is draft else "criteria-reviewed"
            if not transport.native_feedback(messages, call):
                return call, "submit_plan", {"markdown": DRAFT, "criteria": selected}
            return "The criteria are ready for review."
        users = [m["content"] for m in messages if m["role"] == "user"]
        if "Accepted plan revision" in users[-1]:
            assert mapping in users[-1]
            return "The approved requirements are visible."
        prompts = [prompt for prompt in users if "Accepted plan:\n" in prompt]
        assert mapping in prompts[-1]
        if not transport.native_feedback(messages, "criterion-edit"):
            return "criterion-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "The candidate is ready. GOAL_COMPLETE"

    model.answer = answer
    author = EditorClient(workspace)
    async with connect(author) as (connection, _):
        session = await _new(connection, workspace)
        await _prompt(connection, session, "/plan on")
        first = (await _prompt(connection, session, "Draft the criteria.")).field_meta["wairu.dev/plan"]
        assert first["criteria"] == draft
        await _prompt(connection, session, f"/plan revise {first['revision']} {first['digest']} Add the behavior check")
        selected = criteria
        proposal = (await _prompt(connection, session, "Apply the requested mapping.")).field_meta["wairu.dev/plan"]
        assert proposal["criteria"] == criteria and proposal["digest"] != first["digest"]
        await _prompt(connection, session, "/plan show")
        assert f"+- {mapping}" in _messages(author, "agent_message_chunk")
        with pytest.raises(acp.RequestError):
            await _prompt(connection, session, f"/plan accept {proposal['revision']} {first['digest']}")
        await _prompt(connection, session, f"/plan accept {proposal['revision']} {proposal['digest']}")
        tracked = (await _prompt(
            connection, session, f"/goal track {assignment['assignment']} {proposal['revision']} {proposal['digest']}",
        )).field_meta["wairu.dev/goal"]
        await _prompt(connection, session, "Summarize the approved requirements before editing.")
        assert "The approved requirements are visible." in _messages(author, "agent_message_chunk")
    assert tracked["plan_criteria"] == criteria
    assert [row["state"] for row in tracked["criterion_status"]] == ["pending", "pending"]
    assert tracked["criteria"] == ["syntax", "behavior", "smoke"]

    async def goal_cli(*items, code=0):
        return await asyncio.to_thread(cli, "goal", *items, "--session", session, code=code)

    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    run = await goal_cli("run", tracked["at"], "--rounds", 1, "--route", f"deepseek/{transport.MODEL}",
                         "--budget", budget["budget_id"], "--verify-rounds")
    assert run["outcome"] == "ready_for_review"
    goal = run["goal"]
    assert [row["state"] for row in goal["candidate_criterion_status"]["criteria"]] == ["passed", "passed"]
    assert [row["state"] for row in goal["criterion_status"]] == ["pending", "pending"]

    head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 2\n")
    await asyncio.to_thread(behavior_state.write_text, "fail")
    await asyncio.to_thread(smoke_state.write_text, "fail")
    verify = ("worktree", "verify-profile", assignment["assignment"], "--base", assignment["base"], "--head", head)
    failed = await asyncio.to_thread(cli, *verify, code=1)
    observed = await goal_cli("complete", goal["at"], assignment["base"], head, code=1)
    assert [row["state"] for row in observed["criterion_status"]] == ["failed", "passed"]
    behavior = observed["criterion_status"][0]["checks"][1]
    assert behavior == failed["checks"][1]
    waived = await goal_cli("waive", observed["at"], "behavior", "Reviewed this check failure.")
    assert waived["criterion_status"][0]["state"] == "waived"
    assert waived["criterion_status"][0]["checks"][1] == {**behavior, "waiver_at": waived["at"]}
    still_active = await goal_cli("complete", waived["at"], assignment["base"], head, code=1)
    assert still_active["state"] == "active"

    await asyncio.to_thread(smoke_state.write_text, "pass")
    await asyncio.to_thread(cli, *verify, "--round-id", uuid4().hex, code=1)
    refreshed = await goal_cli("complete", still_active["at"], assignment["base"], head, code=1)
    assert refreshed["criterion_status"][0]["state"] == "failed"
    assert "waiver_at" not in refreshed["criterion_status"][0]["checks"][1]
    renewed = await goal_cli("waive", refreshed["at"], "behavior", "Reviewed the current check failure.")
    complete = await goal_cli("complete", renewed["at"], assignment["base"], head)
    assert complete["state"] == "completed" and complete["criterion_status"][0]["state"] == "waived"
    history = await goal_cli("history")
    assert history["events"][-1]["criterion_status"] == complete["criterion_status"]

    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        restored = (await _prompt(connection, session, "/goal status")).field_meta["wairu.dev/goal"]
        assert restored["criterion_status"] == complete["criterion_status"]


@pytest.mark.parametrize("candidate", ["pipeline"], indirect=True)
async def test_goal_blocks_when_a_candidate_pipeline_hides_the_runner_exit(plan_host, candidate):
    from wairu.sessions.goal_candidate_checks import read_candidate_check

    workspace, connect, model, transport, _, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")

    def answer(body):
        messages = body["messages"]
        if not transport.native_feedback(messages, "edit"):
            return "edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 0"}
        return "Candidate edited. GOAL_COMPLETE"

    model.answer = answer
    editor = EditorClient(workspace)
    async with connect(editor) as (connection, _):
        await _initialize(connection, notices=True)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        await _prompt(connection, session,
                      f"/goal run {goal['at']} --rounds 2 --route deepseek/{transport.MODEL} "
                      f"--budget {budget['budget_id']} --verify-rounds")
        await asyncio.wait_for(editor.background_notice.wait(), 60)
        observed = (await _prompt(connection, session, "/goal status")).field_meta
    current = observed["wairu.dev/goal"]
    assert observed["wairu.dev/goalDriver"]["state"] == "blocked"
    assert current["state"] == "active" and current["execution"]["round"]["ordinal"] == 1
    round_ = current["execution"]["round"]
    verification = round_["verification"]
    assert verification["state"] == round_["blocker"]["code"] == "unconfirmed"
    _, behavior = verification["checks"]
    assert behavior["name"] == "behavior" and behavior["test_pipeline_runner"] == "unittest"
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    receipt = read_candidate_check(journal, str(workspace), session, verification["id"], "behavior")
    assert receipt["returncode"] == 0 and receipt["test_pipeline_runner"] == "unittest"
    assert receipt["seq"] == behavior["seq"] and entered.read_text().splitlines() == ["checked"]
    assert (checkout / "answer.py").read_text() == "value = 0\n"


@pytest.mark.parametrize("repair_round", [2, 3, None], ids=["repair", "repair-after-unchanged", "unchanged"])
@pytest.mark.parametrize("fresh", [False, True], ids=["continuation", "fresh"])
@pytest.mark.parametrize("candidate", [None, "diagnostics", "masked", "clipped"], indirect=True,
                         ids=["status", "diagnostics", "masked", "clipped"])
async def test_goal_candidate_feedback_drives_repairs_and_bounds_unchanged_work(plan_host, candidate, repair_round, fresh):
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    sent = []
    discarded = "Earlier worker transcript marker."
    deliver_diagnostics = assignment["verification_profile"]["checks"][1].get("goal_feedback") == "diagnostics"
    check_source = (workspace / "check.py").read_text()
    runner = "go_test" if "example.test/failed" in check_source else "pytest" if "1 failed" in check_source else None
    masked = runner is not None
    failure_state = "inconsistent" if masked else "failed"
    capture_workers = fresh and repair_round == 2 and deliver_diagnostics
    trace_dir = workspace.parent / "acp-traces"
    if capture_workers:
        trace_dir.mkdir(mode=0o700)

        def connect(client):
            return acp.spawn_agent_process(client, *command, "acp", "--trace-dir", str(trace_dir),
                                           "--trace-workers", "--trace-http", cwd=workspace, env=env,
                                           use_unstable_protocol=True)

    def answer(body):
        messages = body["messages"]
        inputs = [m["content"] for m in messages if m["role"] == "user" and "Accepted plan:\n" in m["content"]]
        latest = inputs[-1]
        sent.append(latest)
        if "Round 1 of 4" in latest:
            assert "Previous candidate verifier checks" not in latest
            if not transport.native_feedback(messages, "first-edit"):
                return "first-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 0"}
            return f"{discarded} GOAL_COMPLETE"
        else:
            ordinal = 3 if "Round 3 of 4" in latest else 2
            assert f"Round {ordinal} of 4" in latest
            assert ("Round 2 left the failed candidate unchanged" in latest) == (ordinal == 3)
            assert entered.read_text().splitlines() == ["checked"]
            if fresh:
                _, _, handoff = latest.partition("Previous round handoff (host evidence):\n")
                proof, _ = json.JSONDecoder().raw_decode(handoff)
                assert proof["previous_round"] == ordinal - 1
                verification = proof["verification"]
                assert verification["state"] == "failed"
                checks = verification["checks"]
                assert all(f"Round {ordinal} of 4" in text for text in inputs)
                assert discarded not in json.dumps(messages)
                assert not transport.native_feedback(messages, "first-edit")
            else:
                assert f"Previous candidate verifier checks:\n- syntax: passed\n- behavior: {failure_state}" in latest
                _, _, evidence = latest.partition("Previous check evidence:\n")
                checks = json.JSONDecoder().raw_decode(evidence)[0] if evidence else []
            if deliver_diagnostics:
                syntax, behavior = checks
                assert syntax == {"name": "syntax", "state": "passed"}
                assert behavior["counters"] == {"tests_passed": 0}
                assert behavior["state"] == failure_state
                assert behavior["diagnostics"]["exit_code"] == (0 if masked else 1)
                if masked:
                    assert behavior["test_summary_conflicts"] == behavior["diagnostics"]["test_summary_conflicts"] == [runner]
                assert "Expected value 2, authorization: Bearer [REDACTED]" in behavior["diagnostics"]["stderr"]
                assert "sk-test-fixture" not in latest
            else:
                if fresh:
                    assert checks == [{"name": "syntax", "state": "passed"}, {"name": "behavior", "state": "failed"}]
                assert "Traceback" not in latest
            assert str(workspace.parent) not in latest
            if repair_round == ordinal and not transport.native_feedback(messages, "repair"):
                return "repair", "patch_file", {"path": "answer.py", "old_string": "value = 0", "new_string": "value = 2"}
        return "Candidate prepared for review. GOAL_COMPLETE"

    model.answer = answer
    editor = EditorClient(workspace)
    async with connect(editor) as (connection, _):
        await _initialize(connection, notices=True)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        mode = "--fresh-rounds --deadline-seconds 120" if fresh else "--verify-rounds"
        armed = await _prompt(connection, session,
            f"/goal run {goal['at']} --rounds 4 --route deepseek/{transport.MODEL} --budget {budget['budget_id']} {mode}")
        assert armed.field_meta["wairu.dev/goalDriver"]["state"] == "armed"
        await asyncio.wait_for(editor.background_notice.wait(), 90)
        result = (await _prompt(connection, session, "/goal status")).field_meta
        assert result["wairu.dev/goalDriver"]["state"] == ("ready_for_review" if repair_round else "blocked")
        history = (await _prompt(connection, session, "/goal history")).field_meta["wairu.dev/goalHistory"]
    current = result["wairu.dev/goal"]
    assert current["state"] == "active" and "evidence" not in current
    settled = [event["round"] for event in history["events"] if event["event"] == "goal.round.settled"]
    assert [row["ordinal"] for row in settled] == ([1, 2] if repair_round == 2 else [1, 2, 3])
    first, second, *_ = (row["verification"] for row in settled)
    if fresh:
        assert current["execution"]["fresh_rounds"] == 1 and current["execution"]["deadline"] > 0
        assert settled[1]["worker"] != settled[0]["worker"] and settled[1]["source"] is None
        assert settled[1]["handoff"] == {"source_id": f"{settled[0]['batch']}/1", "generation": settled[0]["generation"]}
        assert first["content_sha256"] in sent[-1]
    if capture_workers:
        observed = [event["execution_activity"] for event in history["events"] if event["event"] == "goal.round.settled"]
        for row, activity in zip(settled, observed, strict=True):
            timeline = await asyncio.to_thread(cli, "swarm", "timeline", row["batch"])
            [capture] = timeline["captures"]
            assert capture["worker"]["batch"] == row["batch"]
            assert timeline["parent"]["candidate_verification"]["id"] == row["verification"]["id"]
            assert activity["phase"] == "round" and activity["elapsed_us"] > 0
            assert activity["admission"] == row["at"]
            worker = activity["worker"]
            assert worker["batch_id"] == row["batch"] and worker["through_seq"] == timeline["journal_tail"]
            assert worker["model_attempts"] == sum(event["kind"] == "attempt.started" for event in timeline["worker_events"])
            assert worker["tool_results"] == sum(event["kind"] == "tool.result" for event in timeline["worker_events"])
            assert worker["tool_timing"]["measured"] > 0
            assert activity["check_activity"]["candidate"]["id"] == row["verification"]["id"]
        from wairu.sessions.swarm_usage import read_conversation_swarm_usage, read_swarm_usage

        usage = (await asyncio.to_thread(cli, "session", "usage", session))["swarm"]
        assert usage["goal_rounds"] == [
            {"goal_id": goal["id"], "round": row["ordinal"], "admission": row["at"], "batch_id": row["batch"]}
            for row in settled
        ]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        workspace_path = str(workspace)
        batches = [await asyncio.to_thread(read_swarm_usage, journal, workspace_path, row["batch"]) for row in settled]
        for key in ("input_tokens", "output_tokens", "usage_samples"):
            assert usage[key] == sum(batch[key] for batch in batches)
        assert usage["spending"]["settled"] == sum(batch["settled"] for batch in batches) > 0
        [plan_turn] = journal.streams(workspace_path, "coding")
        assert read_conversation_swarm_usage(journal, workspace_path, session, turn_id=plan_turn["id"]) is None
        assert read_conversation_swarm_usage(journal, workspace_path, "different-session") is None
    assert first["state"] == "failed" and first["checks"][1]["state"] == failure_state
    if deliver_diagnostics:
        assert first["checks"][1]["counters"] == {"tests_passed": 0}
        assert "worker_feedback" not in json.dumps(history) and "Expected value 2" not in json.dumps(history)
    local_receipt = await asyncio.to_thread(cli, "goal", "checks", first["id"], "behavior", "--session", session)
    assert local_receipt["seq"] == first["checks"][1]["seq"] and "AssertionError" in local_receipt["stderr"]
    hidden = await asyncio.to_thread(cli, "goal", "checks", first["id"], "behavior", "--session", "different-session", code=2)
    assert "no receipt" in hidden
    if repair_round != 2:
        assert second["state"] == "candidate_unchanged" and second["previous"] == first["id"]
        assert second["checks"] == [] and settled[1]["repair_pending"]
        assert settled[2]["repair_after"] == {"ordinal": 2, "verification": second["id"]}
        assert settled[2]["feedback"] == first
    last = settled[-1]["verification"]
    if repair_round:
        assert last["state"] == "passed" and last["content_sha256"] != first["content_sha256"]
        if deliver_diagnostics:
            assert last["checks"][1]["counters"] == {"tests_passed": 1}
    else:
        assert last["state"] == "candidate_unchanged" and last["previous"] == first["id"]
        assert settled[2]["blocker"] == {"code": "candidate_unchanged", "verification": last["id"]}
    assert entered.read_text().splitlines() == ["checked"] * (2 if repair_round else 1)
    count = len(sent)
    resumed = await asyncio.to_thread(cli, "goal", "run", current["at"], "--session", session, code=0 if repair_round else 1)
    assert resumed["outcome"] == result["wairu.dev/goalDriver"]["state"] and len(sent) == count
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (checkout / "answer.py").read_text() == f"value = {2 if repair_round else 0}\n"
    assert git(checkout, "rev-parse", "HEAD").strip() == assignment["base"]
    if repair_round:
        denied = await asyncio.to_thread(
            cli, "goal", "complete", current["at"], assignment["base"], assignment["base"], "--session", session, code=2,
        )
        assert "clean checkout" in denied
        head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 2\n")
        committed = await asyncio.to_thread(cli, "worktree", "verify-profile", assignment["assignment"],
                                            "--base", assignment["base"], "--head", head)
        finished = await asyncio.to_thread(cli, "goal", "complete", current["at"], assignment["base"], head, "--session", session)
        assert finished["state"] == "completed" and finished["evidence"] == committed


@pytest.mark.parametrize("hold", ["model", "verifier"])
async def test_fresh_goal_deadline_fences_recovery_and_candidate_work(plan_host, candidate, hold):
    _, _, model, transport, _, _ = plan_host
    cli, assignment, checkout, verifier_state, verifier_entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    release = Event()
    sent = []
    if hold == "verifier":
        verifier_state.write_text("hold")

    def answer(body):
        sent.append(body["messages"])
        if hold == "model":
            release.wait(18)
        elif not transport.native_feedback(body["messages"], "deadline-edit"):
            return "deadline-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "Work prepared. GOAL_COMPLETE"

    model.answer = answer
    try:
        result = await asyncio.to_thread(
            cli, "goal", "run", goal["at"], "--session", session, "--rounds", "3",
            "--route", f"deepseek/{transport.MODEL}", "--budget", budget["budget_id"],
            "--fresh-rounds", "--deadline-seconds", "8", code=1,
        )
    finally:
        release.set()
        verifier_state.write_text("pass")
    assert result["outcome"] == "deadline_reached" and result["goal"]["state"] == "active"
    execution = result["goal"]["execution"]
    round_ = execution["round"]
    assert round_["ordinal"] == 1
    if hold == "model":
        assert len(sent) == 1 and execution["stop"] == "deadline_reached" and round_["state"] == "expired"
        assert not verifier_entered.exists() and (checkout / "answer.py").read_text() == "value = 1\n"
        spend = await asyncio.to_thread(cli, "budget", "show", budget["budget_id"], "--attempts")
        assert len(spend["attempts"]) == 1 and spend["held"] > 0
    else:
        assert verifier_entered.exists() and (checkout / "answer.py").read_text() == "value = 2\n"
        assert round_["verification"]["state"] == "deadline_reached"
        assert [check["state"] for check in round_["verification"]["checks"]] == ["passed", "deadline_reached"]
    history = await asyncio.to_thread(cli, "goal", "history", "--session", session)
    activity = history["events"][-1]["execution_activity"]
    assert activity["phase"] == "round" and activity["admission"] == round_["at"]
    assert activity["elapsed_us"] > 0 and activity["worker"]["model_attempts"] == len(sent)
    if hold == "model":
        assert "check_activity" not in activity and "seal_sequence" not in activity["worker"]
    else:
        assert activity["worker"]["seal_sequence"] > 0
        assert activity["check_activity"]["candidate"]["checks"][-1]["state"] == "deadline_reached"
    request_count = len(sent)
    reopened = await asyncio.to_thread(cli, "goal", "run", result["goal"]["at"], "--session", session, code=1)
    assert reopened == result and len(sent) == request_count


@pytest.mark.skipif(os.name != "posix", reason="kills a coordinator after a real verifier effect")
@pytest.mark.parametrize("fresh", [False, True], ids=["continuation", "fresh"])
async def test_goal_candidate_checks_recover_without_repeating_an_uncertain_effect(plan_host, candidate, fresh):
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, _, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    sent = []

    def answer(body):
        sent.append(body)
        if not transport.native_feedback(body["messages"], "candidate-edit"):
            return "candidate-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "Candidate prepared. GOAL_COMPLETE"

    model.answer = answer
    marker = workspace.parent / "candidate-check-finished"
    cut = """\
import sys
import time
from pathlib import Path
from wairu.cli.main import app
from wairu.sessions import goal_candidate_checks

marker = Path(sys.argv.pop(1))
original = goal_candidate_checks._preserved
count = 0

def hold(*args):
    global count
    count += 1
    if count == 2:
        marker.touch()
        time.sleep(30)
    return original(*args)

goal_candidate_checks._preserved = hold
app()
"""
    policy = ["--fresh-rounds", "--deadline-seconds", "120"] if fresh else ["--verify-rounds"]
    coordinator = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, str(marker), *command[1:], "goal", "run", str(goal["at"]),
        "--session", session, "--rounds", "2", "--route", f"deepseek/{transport.MODEL}",
        "--budget", budget["budget_id"], *policy, cwd=workspace, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(20):
            while not marker.exists():
                if coordinator.returncode is not None:
                    output, errors = await coordinator.communicate()
                    pytest.fail((output + errors).decode())
                await asyncio.sleep(0.03)
        assert entered.exists()
        current = await asyncio.to_thread(_goal_snapshot, plan_host, session)
        assert current["execution"]["round"]["state"] == "pending"
        observed = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        activity = observed["check_activity"]["candidate"]
        syntax, behavior = activity["checks"]
        assert syntax["name"] == "syntax" and syntax["state"] == "passed" and syntax["elapsed_us"] > 0
        assert behavior["name"] == "behavior" and behavior["state"] == "running"
        assert "finished_at" not in behavior and "elapsed_us" not in behavior
        assert observed["worker_activity"]["state"] == "sealed"
        assert observed["worker_activity"]["goal_coordinator_active"] is True
        assert {key: value for key, value in observed.items() if key not in {"check_activity", "worker_activity"}} == current
        async with connect(EditorClient(workspace)) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            status = await _prompt(connection, session, "/goal status")
            assert status.field_meta["wairu.dev/goal"] == {key: value for key, value in observed.items() if key != "objective"}
    finally:
        if coordinator.returncode is None:
            coordinator.kill()
        await asyncio.wait_for(coordinator.communicate(), timeout=10)

    interrupted = await asyncio.to_thread(cli, "goal", "status", "--session", session)
    assert interrupted["check_activity"]["candidate"]["checks"] == [syntax, {**behavior, "state": "unconfirmed"}]
    await asyncio.to_thread(entered.unlink)
    count = len(sent)
    recovered = await asyncio.to_thread(cli, "goal", "run", current["at"], "--session", session, code=1)
    assert recovered["outcome"] == "blocked" and not entered.exists() and len(sent) == count
    if fresh:
        assert recovered["goal"]["execution"]["deadline"] == current["execution"]["deadline"]
    round_ = recovered["goal"]["execution"]["round"]
    proof = round_["verification"]
    assert proof["state"] == "unconfirmed"
    assert [(row["name"], row["state"]) for row in proof["checks"]] == [("syntax", "passed"), ("behavior", "unconfirmed")]
    assert round_["blocker"] == {"code": "unconfirmed", "verification": proof["id"]}
    assert (await asyncio.to_thread(cli, "goal", "status", "--session", session))["check_activity"] == interrupted["check_activity"]


@pytest.mark.parametrize("candidate", ["diagnostics"], indirect=True)
async def test_goal_candidate_cannot_pass_without_its_required_report(plan_host, candidate):
    _, _, model, transport, _, _ = plan_host
    cli, assignment, _, state, _ = candidate
    state.write_text("missing")
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    model.answer = lambda _: "GOAL_COMPLETE"
    run = await asyncio.to_thread(
        cli, "goal", "run", goal["at"], "--session", session, "--rounds", "2", "--route", f"deepseek/{transport.MODEL}",
        "--budget", budget["budget_id"], "--verify-rounds", code=1,
    )
    assert run["outcome"] == "blocked"
    round_ = run["goal"]["execution"]["round"]
    assert round_["ordinal"] == 1
    verification = round_["verification"]
    assert verification["state"] == "unavailable"
    assert verification["checks"][1]["report_error"] == "missing"
    local = await asyncio.to_thread(cli, "goal", "checks", verification["id"], "behavior", "--session", session)
    assert local["returncode"] == 0 and local["state"] == "unavailable"


@pytest.mark.skipif(os.name != "posix", reason="cuts the coordinator at a real baseline check")
@pytest.mark.parametrize("candidate", ["baseline"], indirect=True)
@pytest.mark.parametrize("case", ["recovered", "unconfirmed", "changed"])
async def test_goal_checks_its_baseline_before_any_writer_request(plan_host, candidate, case):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    requests = []

    def answer(body):
        messages = body["messages"]
        request = next(row["content"] for row in messages if row["role"] == "user" and "Recorded goal baseline:" in row["content"])
        opening = json.loads(request.partition("Recorded goal baseline:\n")[2])
        requests.append(opening)
        assert opening["state"] == "failed" and opening["head"] == assignment["base"]
        [check] = opening["checks"]
        assert check["name"] == "behavior" and check["counters"] == {"tests_passed": 0}
        assert "Expected value 2, authorization: Bearer [REDACTED]" in check["diagnostics"]["stderr"]
        if not transport.native_feedback(messages, "repair"):
            assert entered.read_text().splitlines() == ["checked"]
            return "repair", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "Candidate passes. GOAL_COMPLETE"

    model.answer = answer
    cut = """\
import os, signal, sys
from wairu.cli.main import app
from wairu.sessions import goal_candidate_checks, goal_runner

case = sys.argv.pop(1)
def stop(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

if case == 'unconfirmed':
    goal_candidate_checks._preserved = stop
else:
    goal_runner.settle_baseline = stop
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, case, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "2", "--route", f"deepseek/{transport.MODEL}", "--budget", budget["budget_id"],
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 30)
        assert child.returncode == -signal.SIGKILL, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    round_ = pending["execution"]["round"]
    assert round_["state"] == "checking_base" and round_["ordinal"] == 1
    assert requests == [] and entered.read_text().splitlines() == ["checked"]
    observed = await asyncio.to_thread(cli, "goal", "status", "--session", session)
    baseline = observed["check_activity"]["baseline"]
    [check] = baseline["checks"]
    assert check["name"] == "behavior" and "stderr" not in check and "worker_feedback" not in check
    if case == "unconfirmed":
        assert check["state"] == "unconfirmed" and "finished_at" not in check
    else:
        assert check["state"] == "failed" and check["elapsed_us"] > 0
    if case == "changed":
        (checkout / "answer.py").write_text("value = 7\n")
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session, code=0 if case == "recovered" else 1)
    settled = result["goal"]["execution"]["round"]
    history = await asyncio.to_thread(cli, "goal", "history", "--session", session)
    [baseline_event] = [event for event in history["events"] if event["event"] == "goal.baseline.settled"]
    observed_baseline = baseline_event["execution_activity"]
    assert observed_baseline["admission"] == round_["at"] and observed_baseline["phase"] == "baseline"
    assert "worker" not in observed_baseline
    if case != "recovered":
        assert result["outcome"] == "blocked" and requests == []
        assert settled["blocker"]["code"] == ("unconfirmed" if case == "unconfirmed" else "candidate_changed")
        if case == "unconfirmed":
            assert observed_baseline["check_activity"]["baseline"] == baseline
        assert entered.read_text().splitlines() == ["checked"]
        return
    assert result["outcome"] == "ready_for_review" and len(requests) == 2
    assert settled["batch"] == round_["batch"] and settled["ordinal"] == 1
    assert settled["baseline"]["state"] == "failed" and settled["verification"]["state"] == "passed"
    assert settled["baseline"]["id"] != settled["verification"]["id"]
    activity = (await asyncio.to_thread(cli, "goal", "status", "--session", session))["check_activity"]
    assert activity["baseline"] == baseline
    assert observed_baseline["check_activity"]["baseline"] == baseline
    [worker_event] = [event for event in history["events"] if event["event"] == "goal.round.settled"]
    worker_activity = worker_event["execution_activity"]
    assert observed_baseline["closed_at"] <= worker_activity["opened_at"] <= worker_activity["worker"]["opened_at"]
    assert worker_activity["check_activity"] == {"candidate": activity["candidate"]}
    assert activity["candidate"]["id"] == settled["verification"]["id"]
    assert all(row["state"] == "passed" and row["elapsed_us"] > 0 for row in activity["candidate"]["checks"])
    assert entered.read_text().splitlines() == ["checked", "checked"]
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", settled["batch"])
    assert timeline["parent"]["baseline"]["id"] == settled["baseline"]["id"]


@pytest.mark.skipif(os.name != "posix", reason="stops a real coordinator after round admission")
@pytest.mark.parametrize("candidate", ["diagnostics", "baseline"], indirect=True)
async def test_goal_reopens_the_exact_pending_diagnostic_prompt(plan_host, candidate):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    baseline_enrolled = assignment["verification_profile"]["checks"][1].get("goal_baseline") is True
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    later_inputs = []

    def answer(body):
        messages = body["messages"]
        latest = [row["content"] for row in messages if row["role"] == "user" and "Accepted plan:" in row["content"]][-1]
        if "Round 1 of 2" in latest:
            return "Candidate ready for the baseline check. GOAL_COMPLETE"
        later_inputs.append(latest)
        if not transport.native_feedback(messages, "repair"):
            return "repair", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "Candidate ready for review. GOAL_COMPLETE"

    model.answer = answer
    saved = workspace.parent / "pending-prompt.json"
    cut = """\
import json, os, signal, sys
from pathlib import Path
from wairu.cli.main import app
from wairu.sessions import goal_runner
saved = Path(sys.argv.pop(1))
prepare = goal_runner.prepare_round
def stop_after_admission(*args, **kwargs):
    goal, arguments = prepare(*args, **kwargs)
    if goal['execution']['round']['ordinal'] == 2:
        saved.write_text(json.dumps(arguments['prompt_template']))
        os.kill(os.getpid(), signal.SIGKILL)
    return goal, arguments
goal_runner.prepare_round = stop_after_admission
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, str(saved), *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "2", "--route", f"deepseek/{transport.MODEL}", "--budget", budget["budget_id"], "--fresh-rounds",
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 30)
        assert child.returncode == -signal.SIGKILL, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert later_inputs == []
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    round_ = pending["execution"]["round"]
    assert round_["state"] == "pending" and round_["ordinal"] == 2
    assert entered.read_text().splitlines() == ["checked"]
    if baseline_enrolled:
        history = await asyncio.to_thread(cli, "goal", "history", "--session", session)
        [unchanged] = [event["round"]["verification"] for event in history["events"]
                       if event["event"] == "goal.round.settled"]
        assert unchanged["state"] == "candidate_unchanged" and unchanged["checks"] == []
        assert round_["repair_after"] == {"ordinal": 1, "verification": unchanged["id"]}
        assert round_["feedback"]["id"] == pending["execution"]["baseline"]["id"]
    trace_dir = workspace.parent / "resumed-traces"
    invalid = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session,
                                     "--trace-http-bodies", "5", code=2)
    assert "with --trace-dir" in invalid and not later_inputs
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session,
                                    "--trace-dir", trace_dir, "--trace-http-bodies", "5")
    assert result["outcome"] == "ready_for_review"
    latest = later_inputs[0]
    assert latest == "Task: " + json.loads(saved.read_text()).replace("{{item}}", assignment["assignment"])
    assert "Expected value 2, authorization: Bearer [REDACTED]" in latest
    assert ("Round 1 left the failed candidate unchanged" in latest) == baseline_enrolled
    assert entered.read_text().splitlines() == ["checked", "checked"]
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    [capture] = trace_dir.glob("*.jsonl")
    assert capture.stat().st_mode & 0o777 == 0o600
    request_path = workspace.parent / "retained-request.json"
    body = await asyncio.to_thread(cli, "trace", "body", capture, "1", "1", "--direction", "request", "--output", request_path)
    assert body["state"] == "complete"
    request = json.loads(request_path.read_text())
    assert latest in [row["content"] for row in request["messages"] if row["role"] == "user"]
    assert b"sk-test-fixture" not in request_path.read_bytes() and b"sk-test-fixture" not in capture.read_bytes()
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", round_["batch"])
    assert timeline["captures"][0]["worker"]["batch"] == round_["batch"]
    if baseline_enrolled:
        from wairu.sessions.swarm_timeline import format_swarm_timeline

        assert timeline["parent"]["repair_after"] == {**round_["repair_after"],
                                                       "failed_verification": round_["feedback"]["id"]}
        assert f"Original failed verification {round_['feedback']['id']}" in format_swarm_timeline(timeline)
    verification = result["goal"]["execution"]["round"]["verification"]
    assert timeline["parent"]["candidate_verification"]["id"] == verification["id"]


@pytest.mark.skipif(os.name != "posix", reason="cuts a coordinator after a worktree history checkpoint")
@pytest.mark.parametrize("candidate", ["compaction"], indirect=True)
@pytest.mark.parametrize("rejected_again", [False, True], ids=["retry-passes", "retry-rejected"])
@pytest.mark.parametrize("adapter", ["deepseek", "vllm"])
async def test_goal_recovers_a_definitive_worker_context_rejection(plan_host, candidate, rejected_again, adapter):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    config = Path(command[-1])
    settings = config.read_text() + '\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
    route = f"deepseek:{transport.MODEL}"
    error = {"type": "invalid_request_error", "code": "context_length_exceeded",
             "message": "This worker input exceeded the fixture context limit"}
    if adapter == "vllm":
        base_url = tomllib.loads(settings)["providers"]["deepseek"]["base_url"]
        cards = workspace.parent / "cards"
        (cards / "recovery-vllm").mkdir(parents=True)
        (cards / "recovery-vllm" / f"{transport.MODEL}.json").write_text(json.dumps({
            "provider": "recovery-vllm", "model_id": transport.MODEL, "model_type": "chat",
            "context": {"max_input_tokens": 32768, "max_output_tokens": 4096},
            "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
        }))
        settings += (
            f'\n[providers.recovery-vllm]\ntype="vllm"\ntransport="httpx"\nbase_url={json.dumps(base_url)}\n'
            f'default_model="{transport.MODEL}"\nfallback_context_length=32768\n'
            f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
        )
        route = f"recovery-vllm:{transport.MODEL}"
        error = {
            "type": "BadRequestError", "param": "input_tokens", "code": 400,
            "message": "This model's maximum context length is 6144 tokens. However, your prompt contains "
                       "6145 input tokens, which exceeds this limit even without any output tokens.",
        }
    config.write_text(settings)
    requests = []
    rejection = transport.HttpFailure(400, error)

    def answer(body):
        assert body["model"] == transport.MODEL and body["stream"] is True
        messages = body["messages"]
        assert "Accepted plan:" in json.dumps(messages)
        requests.append(messages)
        if len(requests) == 1:
            return "older", "read_file_lines", {"path": "reference.txt", "limit": 1}
        if len(requests) == 2:
            return "current", "read_file_lines", {"path": "answer.py", "limit": 2}
        if len(requests) == 3:
            assert transport.native_feedback(messages, "current")
            return rejection
        if len(requests) == 4:
            assert transport.native_feedback(messages, "current") == transport.native_feedback(requests[2], "current")
            assert not transport.native_feedback(messages, "older")
            assert len(json.dumps(messages)) < len(json.dumps(requests[2]))
            if rejected_again:
                return rejection
            return "edit", "patch_file", {"path": "answer.py", "old_string": "value = 1\n# candidate note",
                                           "new_string": "value = 2"}
        assert len(requests) == 5 and transport.native_feedback(messages, "edit")
        return "Verified candidate ready for review. GOAL_COMPLETE"

    model.answer = answer
    cut = """\
import os
from wairu.cli.main import app
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.retry.prepared':
        os._exit(74)

RecordedWorkerTurn.add = stop
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--route", route, "--budget", budget["budget_id"],
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 120)
        assert child.returncode == 74, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert len(requests) == 3 and entered.read_text().splitlines() == ["checked"]
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    status = await asyncio.to_thread(cli, "goal", "status", "--session", session)
    worker = status["worker_activity"]
    assert worker["observation"] == "last_observed" and worker["activity"]["phase"] == "context_recovery"
    assert worker["activity"]["context_retry_sequence"] > worker["activity"]["at"]
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session,
                                     code=1 if rejected_again else 0)
    expected_outcome = "failed" if rejected_again else "ready_for_review"
    assert result["outcome"] == expected_outcome and len(requests) == (4 if rejected_again else 5)
    assert (checkout / "answer.py").read_text() == ("value = 1\n# candidate note\n" if rejected_again else "value = 2\n")
    assert entered.read_text().splitlines() == ["checked"] * (1 if rejected_again else 2)
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [turn] = journal.streams(str(workspace), "swarm-turn")
    events = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
    rejected = [row for row in events if row["kind"] == "attempt.context_rejected"]
    assert len(rejected) == (2 if rejected_again else 1)
    if adapter == "vllm":
        assert all(row["body"]["rejection"]["context_window"] == 6144 for row in rejected)
        assert all(row["body"]["rejection"]["instance"] == "recovery-vllm" for row in rejected)
    [retry] = [row for row in events if row["kind"] == "context.retry.prepared"]
    assert retry["body"]["rejection_sequence"] == rejected[0]["seq"]
    assert len([row for row in events if row["kind"] == "effect.started"]) == (2 if rejected_again else 3)
    from wairu.sessions.coding_handoff import CATEGORY
    from wairu.sessions.verified_goals import verified_goal_command

    history = verified_goal_command(journal, str(workspace), session, "history")
    [activity] = [item["execution_activity"] for item in history["events"] if item["event"] == "goal.round.settled"]
    worker = activity["worker"]
    assert worker["context_rejections"] == len(rejected) and worker["context_retries"] == 1
    assert worker["context_retry_stops"] == int(rejected_again)

    if rejected_again:
        [stop] = [row for row in events if row["kind"] == "context.retry.stopped"]
        assert stop["body"]["code"] == "retry_exhausted"
        [batch] = journal.streams(str(workspace), "swarm")
        watch = await asyncio.to_thread(cli, "swarm", "watch", batch["id"], "--once", "--json")
        [member] = watch["members"]
        checkpoint = member["activity"]
        assert member["state"] == "failed" and checkpoint["historical"]
        assert checkpoint["at"] == stop["seq"] and checkpoint["context_rejection_sequence"] == rejected[-1]["seq"]
        assert checkpoint["context_retry_sequence"] == retry["seq"]
        assert checkpoint["context_retry_stop"] == {"code": "retry_exhausted", "request_not_sent": False}

        from wairu.sessions.swarm_view import project_swarm_view, read_swarm_roster

        roster = read_swarm_roster(journal, str(workspace), batch["id"])
        nodes = project_swarm_view(batch["id"], roster)["nodes"]
        [worker_node] = [node for node in nodes if node["id"] == roster["members"][0]["id"]]
        assert "Retry allowance exhausted" in worker_node["detail"]
        assert stop["body"]["reason"] not in json.dumps(watch)
        assert not journal.streams(str(workspace), CATEGORY)
    else:
        [handoff] = journal.streams(str(workspace), CATEGORY)
        [published] = journal.events(str(workspace), CATEGORY, handoff["id"])
        assert published["body"] == retry["body"]["handoff"]
    spend = await asyncio.to_thread(cli, "budget", "show", budget["budget_id"], "--attempts")
    expected_spend = ["settled", "settled", "unknown", "unknown"] if rejected_again else ["settled"] * 4 + ["unknown"]
    assert sorted(item["state"] for item in spend["attempts"]) == expected_spend


@pytest.mark.skipif(os.name != "posix", reason="cuts a coordinator after a worktree history checkpoint")
@pytest.mark.parametrize("candidate", ["compaction"], indirect=True)
async def test_verified_goal_recovers_compacted_owned_evidence(plan_host, candidate):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    config = Path(command[-1])
    original_config = config.read_text()
    config.write_text(original_config + '\n[wairu.swarm_compaction]\nauto = "literal"\nkeep_recent = 2\n'
                      'rolling_threshold_tokens = 950\ncontinuation_threshold_tokens = 3000\n')
    requests = []
    recovered = []

    def answer(body):
        messages = body["messages"]
        contents = "\n".join(row.get("content") or "" for row in messages)
        assert "Accepted plan:" in contents and "Recorded goal baseline:" in contents
        assert "Expected value 2, authorization: Bearer [REDACTED]" in contents
        step = len(requests)
        requests.append(len(json.dumps(body)))
        if step < 4:
            call, path, limit = (("reference.txt", "reference.txt", 1), ("narrow", "answer.py", 1),
                                 ("wide", "answer.py", 2), ("check.py", "check.py", 1))[step]
            return call, "read_file_lines", {"path": path, "limit": limit}
        if step == 4:
            assert transport.native_feedback(messages, "check.py")
            assert not transport.native_feedback(messages, "reference.txt")
            assert not transport.native_feedback(messages, "wide") and not transport.native_feedback(messages, "narrow")
            [handoff] = [row["content"] for row in messages if (row.get("content") or "").startswith(
                "Handoff from settled conversation history",
            )]
            recovered.append(handoff)
            rows = [json.loads(line) for line in handoff.splitlines() if line.startswith("{")]
            [wide] = [row for row in rows if row.get("result_for") == "wide"]
            [narrow] = [row for row in rows if row.get("result_for") == "narrow"]
            page = wide["numbered_read"]
            assert page["lines"] == ["1|value = 1", "2|# candidate note"]
            assert narrow["numbered_read_from"] == wide["source"]
            assert narrow["read_again"]["expected_revision"] == page["revision"]
            assert any("same_text_as" in row for row in rows)
            return "patch", "patch_file", {"path": "answer.py", "old_string": "value = 1\n# candidate note",
                                           "new_string": "value = 2", "expected_revision": page["revision"]}
        assert transport.native_feedback(messages, "patch")
        return "Repaired the candidate. GOAL_COMPLETE"

    model.answer = answer
    cut = """\
import os
from wairu.cli.main import app
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_compaction(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == WORKER_COMPACTION_EVENT and kwargs['step'] == 4:
        os._exit(74)
RecordedWorkerTurn.add = stop_after_compaction
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--route", f"deepseek:{transport.MODEL}", "--budget", budget["budget_id"],
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 35)
        assert child.returncode == 74, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert len(requests) == 4 and entered.read_text().splitlines() == ["checked"]
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    batch = pending["execution"]["round"]["batch"]
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [turn] = journal.streams(str(workspace), "swarm-turn")
    [saved] = [row for row in journal.replay(str(workspace), "swarm-turn", turn["id"])
               if row["kind"] == "context.worker_compacted" and row["body"]["step"] == 4]
    config.write_text(original_config)
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session)
    assert result["outcome"] == "ready_for_review" and len(requests) == 6
    assert recovered == [saved["body"]["text"]] and requests[4] < requests[1]
    assert entered.read_text().splitlines() == ["checked", "checked"]
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", batch)
    [entry] = [row for row in timeline["worker_events"]
               if row["kind"] == "context.worker_compacted" and row["sequence"] == saved["seq"]]
    assert entry["exact_read_pages"] == 1 and entry["after_tokens"] < entry["before_tokens"]
    history = await asyncio.to_thread(cli, "goal", "history", "--session", session)
    [activity] = [item["execution_activity"] for item in history["events"] if item["event"] == "goal.round.settled"]
    worker = activity["worker"]
    cuts = [row for row in timeline["worker_events"] if row["kind"] == "context.worker_compacted"]
    assert worker["dispatches"] == 2 and worker["model_attempts"] == 6
    assert worker["context_compactions"] == len(cuts)
    assert worker["compaction_token_delta"] == {
        "estimated_tokens": sum(row["after_tokens"] - row["before_tokens"] for row in cuts), "measured": len(cuts),
    }


@pytest.mark.skipif(os.name != "posix", reason="cuts the coordinator after its scoped search result")
@pytest.mark.parametrize("changed", [False, True], ids=["recover", "stale"])
async def test_verified_goal_uses_checkout_search_evidence(plan_host, candidate, changed):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    secret = workspace / "outside.txt"
    secret.write_text("Only the operator can see this file.\n")
    requests = []

    def answer(body):
        messages = body["messages"]
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert {"glob", "grep", "patch_file"} <= names
        requests.append(messages)
        if len(requests) == 1:
            return [
                ("files", "glob", {"pattern": "*.py", "path": ".", "max_results": 1}),
                ("outside", "grep", {"pattern": ".", "path": str(secret)}),
                ("match", "grep", {"pattern": "value = 1", "include": "answer.py", "view": "grouped"}),
            ]
        assert not changed
        page = json.loads(transport.native_feedback(messages, "files")[-1][1])
        assert page["matches"] == [str(checkout / "answer.py")] and page["next_search"]["cursor"]
        assert "outside the admitted worktree" in transport.native_feedback(messages, "outside")[-1][1]
        match = json.loads(transport.native_feedback(messages, "match")[-1][1])
        [file] = match["files"]
        assert file["file"] == str(checkout / "answer.py")
        assert file["matches"][0]["content"] == "value = 1"
        assert secret.read_text().strip() not in json.dumps(messages)
        if not transport.native_feedback(messages, "patch"):
            return "patch", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2",
                                           "expected_revision": file["revision"]}
        return "Repaired the candidate. GOAL_COMPLETE"

    model.answer = answer
    cut = """\
import os
from wairu.cli.main import app
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_search(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'tool.result' and kwargs['result'].get('call_id') == 'match':
        os._exit(74)
RecordedWorkerTurn.add = stop_after_search
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--route", f"deepseek:{transport.MODEL}", "--budget", budget["budget_id"], "--verify-rounds",
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 35)
        assert child.returncode == 74, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert len(requests) == 1
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    if changed:
        (checkout / "answer.py").write_text("value = 7\n")
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session, code=1 if changed else 0)
    batch = result["goal"]["execution"]["round"]["batch"]
    if changed:
        assert result["outcome"] in ("failed", "pending") and len(requests) == 1
        status = await asyncio.to_thread(cli, "swarm", "status", batch)
        assert "worker_source_changed" in status["members"][0]["result"]["error"]
        assert (checkout / "answer.py").read_text() == "value = 7\n"
    else:
        assert result["outcome"] == "ready_for_review" and len(requests) == 3
        assert (checkout / "answer.py").read_text() == "value = 2\n"
        timeline = await asyncio.to_thread(cli, "swarm", "timeline", batch)
        assert any(row.get("tool") == "grep" for row in timeline["worker_events"])


@pytest.mark.skipif(os.name != "posix", reason="cuts a goal after an indexed tool result")
async def test_goal_uses_the_retained_index_against_the_assigned_checkout(plan_host, candidate):
    pytest.importorskip("semantiscan.indexing.passages")
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    build = ("index", "build", "--collection", "goal-source", "--keyword-only", "--foreground")
    initial = await asyncio.to_thread(cli, *build)
    generation = initial["generation"]
    config = Path(command[-1])
    original = config.read_text()
    config.write_text(original + f'\n[wairu.goal]\ncode_index = "goal-source@{generation}"\n')
    requests = []

    def answer(body):
        messages = body["messages"]
        requests.append(messages)
        assert "search_review_index" in {tool["function"]["name"] for tool in body["tools"]}
        if feedback := transport.native_feedback(messages, "after-edit"):
            report = json.loads(feedback[-1][1])
            assert all(row["file_path"] != "answer.py" for row in report["results"])
            assert any(row.get("file_path") == "answer.py" and row["status"] == "stale" for row in report["withheld"])
            return "The matched file was fixed. GOAL_COMPLETE"
        if transport.native_feedback(messages, "patch"):
            return "after-edit", "search_review_index", {"query": "value"}
        if feedback := transport.native_feedback(messages, "indexed"):
            report = json.loads(feedback[-1][1])
            assert report["generation"] == generation and report["worktree"] == assignment["assignment"]
            hit = next(row for row in report["results"] if row["file_path"] == "answer.py")
            assert hit["next_read"]["path"] == str(checkout / "answer.py")
            assert "value = 1" in hit["content"]
            assert "value = 99" not in feedback[-1][1]
            return "patch", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2",
                                           "expected_revision": hit["file_revision"]}
        return "indexed", "search_review_index", {"query": "value"}

    model.answer = answer
    cut = """\
import os
from wairu.cli.main import app
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_match(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'tool.result' and kwargs['result'].get('call_id') == 'indexed':
        os._exit(74)
RecordedWorkerTurn.add = stop_after_match
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--route", f"deepseek:{transport.MODEL}", "--budget", budget["budget_id"], "--verify-rounds",
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 35)
        assert child.returncode == 74, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert len(requests) == 1
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    (workspace / "answer.py").write_text("value = 99\n")
    current = await asyncio.to_thread(cli, *build)
    assert current["generation"] != generation
    prune = await asyncio.to_thread(cli, "index", "prune", "--collection", "goal-source", "--keep", "1", "--dry-run")
    assert prune["generations"] == [{"status": "retained_for_goal", "generation": generation,
                                     "vector_index": False, "goal": goal["id"]}]
    config.write_text(original)
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session)
    assert result["outcome"] == "ready_for_review" and len(requests) == 4
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "answer.py").read_text() == "value = 99\n"
    batch = result["goal"]["execution"]["round"]["batch"]
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", batch)
    [original_search, _] = [row for row in timeline["worker_events"]
                            if row["kind"] == "tool.result" and row.get("tool") == "search_review_index"]
    path = workspace.parent / "mounted-worker-search.json"
    await asyncio.to_thread(
        cli, "swarm", "receipt", batch, original_search["turn_id"], original_search["sequence"],
        "--export-search", path,
    )
    receipt = json.loads(path.read_text())
    assert receipt["scope"]["generation"] == generation
    [hit] = [row for row in receipt["hits"] if row["path"] == "answer.py"]
    assert hit["excerpt"] == "value = 1"
    assert len(requests) == 4


@pytest.mark.skipif(os.name != "posix", reason="cuts a goal after a worktree history checkpoint")
async def test_goal_recovers_a_mounted_search_excerpt_after_edit_and_restart(plan_host, candidate):
    pytest.importorskip("semantiscan.indexing.passages")
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    build = ("index", "build", "--collection", "goal-history", "--keyword-only", "--foreground")
    generation = (await asyncio.to_thread(cli, *build))["generation"]
    config = Path(command[-1])
    original_config = config.read_text()
    config.write_text(original_config + f'\n[wairu.goal]\ncode_index = "goal-history@{generation}"\n'
                      '\n[wairu.swarm_compaction]\nauto = "literal"\nkeep_recent = 1\n'
                      'rolling_threshold_bytes = 1800\nrolling_reopen_text_reads = true\n')
    requests, observed = [], {}

    def answer(body):
        messages = body["messages"]
        step = len(requests)
        requests.append(step)
        if step == 0:
            return "indexed", "search_review_index", {"query": "value"}
        if step == 1:
            report = json.loads(transport.native_feedback(messages, "indexed")[-1][1])
            assert report["generation"] == generation and report["worktree"] == assignment["assignment"]
            hit = next(row for row in report["results"] if row["file_path"] == "answer.py")
            assert hit["next_read"]["path"] == str(checkout / "answer.py")
            observed["hit"] = hit
            return "patch", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2",
                                           "expected_revision": hit["file_revision"]}
        if step == 2:
            assert not transport.native_feedback(messages, "indexed")
            quotes = [row for message in messages if message["role"] == "assistant"
                      for line in (message.get("content") or "").splitlines() if line.startswith("{")
                      and (row := json.loads(line)).get("result_for") == "indexed"]
            [quote] = quotes
            assert "saved_text" in quote, "The worktree history cut detached the native index result"
            return "index-page", "read_saved_text", {"ref": quote["saved_text"]}
        if step == 3:
            page = json.loads(transport.native_feedback(messages, "index-page")[-1][1])
            assert page["scope"] == "historical code search index"
            match = next(row for line in page["data"].splitlines()
                         if (row := json.loads(line))["path"] == "answer.py")
            return "excerpt", "read_saved_text", {"ref": match["saved_text"]}
        assert step == 4
        excerpt = json.loads(transport.native_feedback(messages, "excerpt")[-1][1])
        assert excerpt["scope"] == "historical code search excerpt"
        assert excerpt["data"] == observed["hit"]["content"] and excerpt["revision"] == observed["hit"]["file_revision"]
        observed["excerpt"] = excerpt
        return "Repaired the candidate using the verified earlier evidence. GOAL_COMPLETE"

    model.answer = answer
    cut = """\
import os
from wairu.cli.main import app
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_compaction(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == WORKER_COMPACTION_EVENT and kwargs['step'] == 2:
        os._exit(74)
RecordedWorkerTurn.add = stop_after_compaction
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--route", f"deepseek:{transport.MODEL}", "--budget", budget["budget_id"], "--verify-rounds",
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 45)
        assert child.returncode == 74, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert requests == [0, 1] and (checkout / "answer.py").read_text() == "value = 2\n"
    (workspace / "answer.py").write_text("value = 99\n")
    assert (await asyncio.to_thread(cli, *build))["generation"] != generation
    config.write_text(original_config)
    pending = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    status, expired, output, error = await asyncio.to_thread(
        transport.invoke, command[0], [*command[1:], "goal", "run", str(pending["at"]), "--session", session],
        env, workspace, 90,
    )
    assert not expired and status == 0, (output + error).decode(errors="replace")
    result = json.loads(output)
    assert result["outcome"] == "ready_for_review" and requests == list(range(5))
    assert observed["excerpt"]["data"] == "value = 1"
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "answer.py").read_text() == "value = 99\n"
    batch = result["goal"]["execution"]["round"]["batch"]
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", batch)
    [search] = [row for row in timeline["worker_events"]
                if row["kind"] == "tool.result" and row.get("tool") == "search_review_index"]
    pages = [row["saved_text_page"] for row in timeline["worker_events"] if "saved_text_page" in row]
    assert len(pages) == 2 and all(page["source_result_sequence"] == search["sequence"] for page in pages)
    from wairu.sessions.saved_search_reads import saved_search_index
    from wairu.sessions.swarm_timeline import resolve_worker_tool_turn_in

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn, _ = resolve_worker_tool_turn_in(journal, db, str(workspace), batch, search["turn_id"])
        turn.load_in(db)
    key = turn.call_key(0, "indexed")
    index = saved_search_index(turn, 0, "indexed")
    assert index["tool_name"] == "search_review_index"
    proof = turn.effects[key]["proof"]
    turn.effects[key]["proof"] = {"local_read": True}
    assert saved_search_index(turn, 0, "indexed") is None
    turn.effects[key]["proof"] = proof
    turn.results[key]["result"]["result"]["worktree"] = "0" * 32
    assert saved_search_index(turn, 0, "indexed") is None


async def test_acp_goal_driver_waits_for_a_conversation_owned_by_another_connection(plan_host, candidate):
    workspace, connect, model, transport, _, _ = plan_host
    cli, assignment, _, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    worker_started, finish_worker = Event(), Event()
    prompt_started, finish_prompt = Event(), Event()
    second_round = Event()
    prompt = "Hold the operator's foreground conversation."

    def answer(body):
        def hold(started, finished, result):
            def reply():
                started.set()
                assert finished.wait(30)
                return result

            return reply

        users = [m["content"] for m in body["messages"] if m["role"] == "user"]
        if transport.TITLE in json.dumps(body["messages"]) and not body.get("tools"):
            return "Foreground goal fixture"
        worker_inputs = [text for text in users if "Accepted plan:\n" in text]
        if worker_inputs:
            if "Round 1 of 2" in worker_inputs[-1]:
                return hold(worker_started, finish_worker, "Candidate reviewed. GOAL_COMPLETE")
            else:
                assert "Round 2 of 2" in worker_inputs[-1]
                second_round.set()
            return "Candidate reviewed. GOAL_COMPLETE"
        assert any(prompt in text for text in users)
        return hold(prompt_started, finish_prompt, "Operator conversation settled.")

    model.answer = answer
    runner = EditorClient(workspace)
    async with connect(runner) as (owner, _), connect(EditorClient(workspace)) as (other, _):
        await _initialize(owner, notices=True)
        await owner.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        await _initialize(other)
        await other.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        armed = await asyncio.wait_for(_prompt(owner, session,
            f"/goal run {goal['at']} --rounds 2 --route deepseek/{transport.MODEL} --budget {budget['budget_id']}"), 10)
        assert armed.field_meta["wairu.dev/goalDriver"]["state"] == "armed"
        assert armed.field_meta["wairu.dev/goal"]["at"] == goal["at"]
        conversation = None
        try:
            assert await asyncio.to_thread(worker_started.wait, 15)
            status = (await _prompt(owner, session, "/goal status")).field_meta["wairu.dev/goal"]
            worker = status["worker_activity"]
            assert worker["batch_id"] == status["execution"]["round"]["batch"]
            assert worker["observation"] == "live" and worker["activity"]["phase"] == "model_request"
            conversation = asyncio.create_task(_prompt(other, session, prompt))
            assert await asyncio.to_thread(prompt_started.wait, 15)
            finish_worker.set()
            async with asyncio.timeout(12):
                while True:
                    current = await asyncio.to_thread(_goal_snapshot, plan_host, session)
                    if current["execution"]["round"]["state"] == "settled":
                        break
                    await asyncio.sleep(0.05)
            assert current["execution"]["round"]["ordinal"] == 1
            assert not await asyncio.to_thread(second_round.wait, 0.8)
            waiting = await _prompt(owner, session, "/goal status")
            assert waiting.field_meta["wairu.dev/goal"]["at"] == current["at"]
            assert waiting.field_meta["wairu.dev/goalDriver"]["state"] == "armed"
        finally:
            finish_worker.set()
            finish_prompt.set()
            if conversation is not None:
                await asyncio.wait_for(conversation, 15)
        await asyncio.wait_for(runner.background_notice.wait(), 18)
        notices = [update for sid, update in runner.updates if sid == session and update.session_update == "notice"]
        assert len(notices) == 1
        assert notices[0].field_meta["wairu.dev/goalDriver"]["state"] == "limit_reached"
        assert second_round.is_set()
        state = (await _prompt(owner, session, "/goal status")).field_meta
        assert state["wairu.dev/goal"]["execution"]["round"]["ordinal"] == 2
        assert state["wairu.dev/goal"]["state"] == "active"


@pytest.mark.skipif(os.name != "posix", reason="uses an AVUI terminal")
async def test_avui_goal_controls_remain_available_during_a_foreground_round(plan_host, candidate):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, _, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    entered, released = Event(), Event()
    rounds = []

    def answer(body):
        assert body.get("model") == transport.MODEL
        assert body.get("thinking") == {"type": "enabled"} and body.get("reasoning_effort") == "high"
        inputs = [m["content"] for m in body["messages"] if m["role"] == "user" and "Accepted plan:\n" in m["content"]]
        rounds.append(inputs[-1].splitlines()[2])
        entered.set()
        assert released.wait(30)
        return "First round settled. GOAL_COMPLETE"

    model.answer = answer

    def terminal_goal():
        trace_dir = workspace.parent / "avui-traces"
        trace_dir.mkdir(mode=0o700)
        with Peer([*command, "run", "--engine", "lite", "--record-turns", "--session", session,
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL,
                   "--trace-dir", str(trace_dir), "--trace-workers"],
                  {**env, "TERM": "xterm-256color"}, workspace, 25, workspace.parent / "goal-driver.log") as terminal:
            terminal.terminal(b"Enter sends")
            route = f"deepseek:{transport.MODEL}?effort=high"
            arm = f"/goal run {goal['at']} --rounds 2 --route {route} --budget {budget['budget_id']}"
            terminal.send((arm + "\r").encode())
            try:
                terminal.terminal(b"Goal runner armed")
                assert entered.wait(15)
                pending = _goal_snapshot(plan_host, session)
                assert pending["execution"]["round"]["state"] == "pending"
                terminal.send(b"/goal status\r")
                terminal.terminal(b"Provider request")
                terminal.send(f"/goal pause {pending['at']}\r".encode())
                terminal.terminal(b"Goal paused")
            finally:
                released.set()
            terminal.terminal(b"Goal runner disarmed")
            terminal.send(b"/quit\r")
            assert terminal.process.wait(timeout=12) == 0

    await asyncio.to_thread(terminal_goal)
    paused = await asyncio.to_thread(_goal_snapshot, plan_host, session)
    assert paused["state"] == "paused" and paused["execution"]["round"]["state"] == "settled"
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", paused["execution"]["round"]["batch"])
    assert len(timeline["captures"]) == 1
    assert len(rounds) == 1
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        await _prompt(connection, session, f"/goal resume {paused['at']}")
        view = (await _prompt(connection, session, "/goal status")).field_meta
        assert view["wairu.dev/goalDriver"]["state"] == "idle"
        assert view["wairu.dev/goal"]["state"] == "active"
        assert view["wairu.dev/goal"]["execution"]["round"]["ordinal"] == 1
    assert len(rounds) == 1


@pytest.mark.skipif(os.name != "posix", reason="loses a real goal coordinator during a tool effect")
async def test_goal_status_follows_the_provider_and_tool_until_coordinator_loss(plan_host, candidate):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    entered, release = Event(), Event()
    marker = workspace.parent / "tool-admitted"
    new_text = "value = 2  # private tool arguments"

    def answer(body):
        assert "Accepted plan:" in json.dumps(body["messages"])

        def held_reply():
            entered.set()
            assert release.wait(30)
            return "edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": new_text}

        return held_reply

    model.answer = answer
    pause = """\
import sys
from pathlib import Path
from threading import Event
from wairu.cli.main import app
from wairu.sessions.file_effect import FileEffectAdmission

marker = Path(sys.argv.pop(1))
original = FileEffectAdmission._start

def hold(self):
    if sys.stdin.buffer.read(1) != b'1':
        raise RuntimeError('Expected the watcher to observe the approval before admission')
    original(self)
    marker.touch()
    Event().wait()

FileEffectAdmission._start = hold
app()
"""
    owner = await asyncio.create_subprocess_exec(
        sys.executable, "-c", pause, str(marker), *command[1:], "goal", "run", str(goal["at"]),
        "--session", session, "--rounds", "1", "--route", f"deepseek:{transport.MODEL}", "--budget", budget["budget_id"],
        cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    watcher = await asyncio.create_subprocess_exec(
        *command, "goal", "watch", "--session", session, "--json", cwd=workspace, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )

    async def await_phase(phase, observation, *, tool_stage=None):
        async with asyncio.timeout(15):
            while line := await watcher.stdout.readline():
                row = json.loads(line)
                assert row["schema"] == "wairu.goal.watch.v1" and row["goal"]["id"] == goal["id"]
                worker = row["goal"].get("worker_activity", {})
                activity = worker.get("activity", {})
                if worker.get("observation") != observation or activity.get("phase") != phase:
                    continue
                if tool_stage is None or any(
                    call["tool"] == "patch_file" and call["stage"] == tool_stage for call in activity["pending"]
                ):
                    return worker
        pytest.fail((await watcher.communicate())[1].decode())

    try:
        assert await asyncio.to_thread(entered.wait, 20)
        pending = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        worker = pending["worker_activity"]
        assert worker["state"] == "started" and worker["observation"] == "live"
        assert worker["activity"]["phase"] == "model_request" and worker["activity"]["instance"] == "deepseek"
        assert worker["activity"]["prepared_context"]["messages"] > 0
        assert (await await_phase("model_request", "live"))["batch_id"] == worker["batch_id"]
        release.set()
        approved = await await_phase("tools", "live", tool_stage="approved")
        assert approved["batch_id"] == worker["batch_id"]
        owner.stdin.write(b"1")
        await owner.stdin.drain()
        async with asyncio.timeout(15):
            while not marker.exists():
                if owner.returncode is not None:
                    stdout, stderr = await owner.communicate()
                    pytest.fail(f"Goal runner exited {owner.returncode}: {(stderr or stdout).decode()}")
                await asyncio.sleep(0.03)
        current = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        tool = current["worker_activity"]
        assert current["at"] == pending["at"] and tool["batch_id"] == worker["batch_id"]
        assert tool["state"] == "started" and tool["observation"] == "live"
        assert tool["activity"]["phase"] == "tools"
        [call] = tool["activity"]["pending"]
        assert call["tool"] == "patch_file" and call["stage"] == "running"
        assert call["at"] > approved["activity"]["pending"][0]["at"]
        assert new_text not in json.dumps(tool)
        assert await await_phase("tools", "live", tool_stage="running") == tool
        owner.kill()
        await asyncio.wait_for(owner.communicate(), timeout=10)
        lost = {**tool, "observation": "last_observed", "goal_coordinator_active": False}
        assert await await_phase("tools", "last_observed", tool_stage="running") == lost
        interrupted = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        assert interrupted["worker_activity"] == lost and interrupted["at"] == current["at"]
        assert (checkout / "answer.py").read_text() == "value = 1\n"
        watcher.send_signal(signal.SIGINT)
        await asyncio.wait_for(watcher.communicate(), timeout=10)
        assert watcher.returncode == 130
    finally:
        release.set()
        if owner.returncode is None:
            owner.kill()
            await asyncio.wait_for(owner.communicate(), timeout=10)
        if watcher.returncode is None:
            watcher.kill()
            await asyncio.wait_for(watcher.communicate(), timeout=10)


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
@pytest.mark.parametrize("hold_observer", [False, True], ids=["quiet", "stalled-transcript"])
async def test_companion_queues_and_completes_the_exact_verified_goal(plan_host, candidate, hold_observer):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    config = Path(command[-1])
    config.write_text(config.read_text().replace('[wairu.protocol]\n', '[wairu.protocol]\naccept_attached_prompts=true\n'))
    session, goal = await _track_goal(plan_host, assignment)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    anchor = next(row["id"] for row in journal.streams(str(workspace), "coding") if row["parent"] == session)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "240")
    route = f"deepseek:{transport.MODEL}"
    worker_requests = []

    def answer(body):
        messages = body["messages"]
        assert "Round 1 of 2" in json.dumps(messages)
        worker_requests.append(body)
        if not transport.native_feedback(messages, "companion-edit"):
            return "companion-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return "Candidate ready for review. GOAL_COMPLETE"

    model.answer = answer
    gate, stall_entered = workspace.parent / "hold-observer", workspace.parent / "observer-is-waiting"
    host_command = (*command, "host")
    if hold_observer:
        delayed_reply = """\
import json
import sys
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

gate, observed = map(Path, sys.argv[1:3])
del sys.argv[1:3]
reply = HostConnection.reply

def hold(self, frame):
    if gate.exists() and not observed.exists() and json.loads(frame).get('method') == 'conversation.transcript':
        observed.touch()
        deadline = time.monotonic() + 12
        while gate.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        observed.with_suffix('.finished').touch()
    return reply(self, frame)

HostConnection.reply = hold
main()
"""
        host_command = (sys.executable, "-c", delayed_reply, str(gate), str(stall_entered), *command[1:], "host")
    with TemporaryDirectory(prefix="verified-goal-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint, "--read-only", command=(*command, "host")) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                assert await client.read_verified_goal(anchor) == _goal_snapshot(plan_host, session)
                with pytest.raises(HostError) as forbidden:
                    await client.submit_verified_goal_run(anchor, uuid4().hex, at=goal["at"], limit=2,
                                                          route=route, budget=budget["budget_id"])
                assert forbidden.value.error["code"] == "forbidden"

        with local_host(workspace, workspace, endpoint, command=host_command) as process:
            async with ready_socket(process, endpoint, workspace) as client:
                obsolete = uuid4().hex
                fields = {"limit": 2, "route": route, "budget": budget["budget_id"], "verify_rounds": True}
                saved = await client.submit_verified_goal_run(anchor, obsolete, at=goal["at"], **fields)
                assert saved == await client.submit_verified_goal_run(anchor, obsolete, at=goal["at"], **fields)
                with pytest.raises(HostError) as changed:
                    await client.submit_verified_goal_run(anchor, obsolete, at=goal["at"], **{**fields, "limit": 1})
                assert changed.value.error["code"] == "conflict"
                selection = next_goal_run(journal, str(workspace), session)
                with patch("wairu.sessions.goal_rounds._append", side_effect=RuntimeError("cut before reservation")):
                    with pytest.raises(RuntimeError, match="cut before reservation"):
                        prepare_round(journal, str(workspace), session, goal["at"], {}, limit=2, submission=selection)
                assert await client.verified_goal_run_status(anchor, obsolete) == saved
                assert "execution" not in _goal_snapshot(plan_host, session)
                async with connect(EditorClient(workspace)) as (editor, _):
                    await _initialize(editor)
                    await editor.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                    observed = await _prompt(editor, session, f"/goal run status {obsolete}")
                    assert observed.field_meta["wairu.dev/goalRunRequest"] == saved
                    withdrawn = await _prompt(editor, session, f"/goal run withdraw {obsolete}")
                    assert withdrawn.field_meta["wairu.dev/goalRunRequest"]["state"] == "withdrawn"
                    assert withdrawn.field_meta["wairu.dev/goalRunRequest"] == await client.withdraw_verified_goal_run(anchor, obsolete)
                stale = await client.submit_verified_goal_run(anchor, uuid4().hex, at=goal["at"], **fields)
                paused = await client.change_verified_goal(anchor, "pause", at=goal["at"])
                assert (await client.verified_goal_run_status(anchor, stale["command_id"]))["state"] == "superseded"
                with pytest.raises(HostError) as conflict:
                    await client.change_verified_goal(anchor, "resume", at=goal["at"])
                assert conflict.value.error["code"] == "conflict"
                active = await client.change_verified_goal(anchor, "resume", at=paused["at"])

                owner = [*command, "run", "--engine", "lite", "--record-turns", "--session", session,
                         "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL]
                attached = [*command, "turn", "attach", anchor, "--socket", str(endpoint), "--conversation"]
                terminal_env = {**env, "TERM": "xterm-256color"}

                def queue_while_owner_holds_draft():
                    with Peer(owner, terminal_env, workspace, 50, workspace.parent / "verified-owner.log") as terminal:
                        terminal.terminal(b"Enter sends")
                        terminal.send(b"Keep this owner draft")
                        terminal.terminal(b"Keep this owner draft")
                        with Peer(attached, terminal_env, workspace, 40, workspace.parent / "verified-attach.log") as peer:
                            peer.terminal(b"Shared host connected")
                            peer.send(b"/goal status\r")
                            peer.terminal(f"revision {active['at']}".encode())
                            if hold_observer:
                                gate.touch()
                            try:
                                if hold_observer:
                                    import time

                                    deadline = time.monotonic() + 5
                                    while not stall_entered.exists() and time.monotonic() < deadline:
                                        time.sleep(0.01)
                                    assert stall_entered.exists()
                                peer.send((f"/goal run {active['at']} --rounds 2 --route {route} "
                                           f"--budget {budget['budget_id']} --verify-rounds\r").encode())
                                peer.terminal(b"Goal run queued")
                                if hold_observer:
                                    assert not stall_entered.with_suffix(".finished").exists()
                            finally:
                                gate.unlink(missing_ok=True)
                            peer.send(b"/quit\r")
                            assert peer.process.wait(timeout=8) == 0
                        assert not worker_requests
                        terminal.kill()

                await asyncio.to_thread(queue_while_owner_holds_draft)
                queued = await client.verified_goal_run_status(anchor)
                assert queued["state"] == "queued" and queued["at"] == active["at"]
                assert await client.read_verified_goal(anchor) == active

                def recover_owner():
                    with Peer(owner, terminal_env, workspace, 45, workspace.parent / "verified-resume.log") as terminal:
                        terminal.terminal(b"Goal runner ready for review")
                        terminal.send(b"/goal run status\r")
                        terminal.terminal(b"Goal run admitted")
                        terminal.send(b"/goal status\r")
                        terminal.terminal(b"Candidate checks passed")
                        terminal.terminal("behavior · passed · ".encode())
                        terminal.send(b"/quit\r")
                        assert terminal.process.wait(timeout=8) == 0

                await asyncio.to_thread(recover_owner)
                settled = await client.read_verified_goal(anchor)
                round_ = settled["execution"]["round"]
                receipt = await client.verified_goal_run_status(anchor, queued["command_id"])
                assert receipt == {**queued, "state": "admitted", "batch_id": round_["batch"],
                                   "ordinal": 1, "round_at": round_["at"]}
                assert receipt == await client.submit_verified_goal_run(anchor, queued["command_id"], at=active["at"], **fields)
                assert round_["verification"]["state"] == "passed" and len(worker_requests) == 2
                assert all(check["elapsed_us"] > 0 for check in settled["check_activity"]["candidate"]["checks"])
                usage = await client.read_conversation_usage(anchor)
                [goal_round] = usage["swarm"]["goal_rounds"]
                assert goal_round == {"goal_id": goal["id"], "round": 1, "admission": round_["at"], "batch_id": round_["batch"]}
                assert usage["swarm"]["usage_samples"] == 2

                def observe_usage():
                    with Peer(attached, terminal_env, workspace, 30, workspace.parent / "verified-usage.log") as peer:
                        peer.terminal(b"Shared host connected")
                        peer.send(b"/usage\r")
                        peer.terminal(b"1 verified goal round")
                        peer.send(b"/goal history\r")
                        peer.terminal(b"2 model attempts")
                        peer.send(b"/quit\r")
                        assert peer.process.wait(timeout=8) == 0

                await asyncio.to_thread(observe_usage)
                assert (checkout / "answer.py").read_text() == "value = 2\n"
                assert (workspace / "answer.py").read_text() == "value = 1\n"
                head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 2\n")
                base = assignment["base"]
                passed = await asyncio.to_thread(cli, "worktree", "verify-profile", assignment["assignment"],
                                                 "--base", base, "--head", head)
                complete = await client.change_verified_goal(anchor, "complete", at=settled["at"], base=base, head=head)
                assert complete["state"] == "completed" and complete["evidence"] == passed
                finished = await asyncio.to_thread(cli, "goal", "watch", "--session", session, "--json")
                assert finished["goal"] == await client.read_verified_goal(anchor)
                history = await client.verified_goal_history(anchor)
                assert history["events"][-1]["event"] == "goal.completed"
                assert [item["round"]["ordinal"] for item in history["events"] if item["event"] == "goal.round.opened"] == [1]
                [history_round] = [item["execution_activity"] for item in history["events"] if item["event"] == "goal.round.settled"]
                assert history_round["worker"]["batch_id"] == round_["batch"]
                assert history_round["worker"]["model_attempts"] == usage["swarm"]["usage_samples"]


@pytest.mark.skipif(os.name != "posix", reason="kills the goal coordinator across a native swarm settlement")
@pytest.mark.parametrize("cut_at", ["before_dispatch", "before_settlement"])
async def test_goal_run_recovers_round_and_keeps_one_scoped_writer(plan_host, candidate, cut_at):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    (workspace / "outside.py").write_text("protected\n")
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    seen = []

    def answer(body):
        messages = body["messages"]
        latest = [m["content"] for m in messages if m["role"] == "user" and "Accepted plan:" in m["content"]][-1]
        seen.append(latest)
        assert "# Update the answer" in latest
        expected = {"read_file_lines", "patch_file", "edit_file"}
        if cut_at != "before_dispatch":
            expected.update(("glob", "grep", "patch_files"))
        assert {row["function"]["name"] for row in body["tools"]} == expected
        if "Round 2 of 2" in latest:
            assert transport.native_feedback(messages, "goal-edit")
            return "The existing candidate addresses the plan. GOAL_COMPLETE"
        assert "Round 1 of 2" in latest
        if receipt := transport.native_feedback(messages, "goal-edit"):
            assert json.loads(receipt[-1][1])["revision"].startswith("sha256:")
            assert "denied" in transport.native_feedback(messages, "outside-root")[-1][1].lower()
            return "Prepare the candidate for review. GOAL_COMPLETE"
        return [
            ("goal-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}),
            ("outside-root", "patch_file", {"path": str(workspace / "outside.py"), "old_string": "protected", "new_string": "bad"}),
        ]

    model.answer = answer
    marker = workspace.parent / cut_at
    cut = """\
import sys
import time
from pathlib import Path
from wairu.cli.main import app
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.sessions import goal_runner

marker = Path(sys.argv.pop(1))

def hold(*args):
    marker.touch()
    time.sleep(30)

async def hold_launch(*args, **kwargs):
    hold()

if marker.name == "before_dispatch":
    runtime = goal_runner._runtime
    async def without_search(*args, **kwargs):
        return await runtime(*args, **{**kwargs, "search": False})
    goal_runner._runtime = without_search
    scope = SubagentsPlugin.worktree_scope
    def edit_only(self, **options):
        tools, catalog = scope(self, **options)
        return ([entry for entry in tools if entry[0].name != "patch_files"],
                [row for row in catalog if row["schema"]["name"] != "patch_files"])
    SubagentsPlugin.worktree_scope = edit_only
    LocalSwarm._launch = hold_launch
else:
    goal_runner.settle_round = hold
app()
"""
    run = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, str(marker), *command[1:], "goal", "run", str(goal["at"]),
        "--session", session, "--rounds", "2", "--route", f"deepseek/{transport.MODEL}",
        "--budget", budget["budget_id"], cwd=workspace, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(20):
            while not marker.exists():
                if run.returncode is not None:
                    pytest.fail((await run.communicate())[1].decode())
                await asyncio.sleep(0.03)
        pending = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        first = pending["execution"]["round"]
        assert first["state"] == "pending" and first["ordinal"] == 1
        denied = await asyncio.to_thread(
            cli, "goal", "complete", pending["at"], assignment["base"], assignment["base"], "--session", session, code=2,
        )
        assert "Settle the pending goal round" in denied
        expected_value = 1 if cut_at == "before_dispatch" else 2
        assert (checkout / "answer.py").read_text() == f"value = {expected_value}\n"
        if cut_at == "before_dispatch":
            assert seen == []
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        assert (workspace / "outside.py").read_text() == "protected\n"
        leased = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session, code=2)
        assert "Another coordinator owns this stream" in leased
    finally:
        if run.returncode is None:
            run.kill()
        await asyncio.wait_for(run.communicate(), timeout=10)

    before = len(seen)
    result = await asyncio.to_thread(cli, "goal", "run", pending["at"], "--session", session)
    assert result["outcome"] == "limit_reached" and result["goal"]["state"] == "active"
    assert "evidence" not in result["goal"]
    second = result["goal"]["execution"]["round"]
    assert second["ordinal"] == 2 and second["state"] == "settled" and second["generation"] == 1
    assert second["worker"] == f"{first['batch']}/1" and second["source"] == second["worker"]
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    new_requests = 3 if cut_at == "before_dispatch" else 1
    assert len(seen) == before + new_requests
    assert "Round 2 of 2" in seen[-1]
    history = await asyncio.to_thread(cli, "goal", "history", "--session", session)
    rounds = [event["round"] for event in history["events"] if "round" in event]
    assert [(row["ordinal"], row["state"]) for row in rounds] == [
        (1, "pending"), (1, "settled"), (2, "pending"), (2, "settled"),
    ]
    assert [row["batch"] for row in rounds[:2]] == [first["batch"]] * 2
    assert rounds[1]["generation"] == (2 if cut_at == "before_dispatch" else 1)
    timeline = await asyncio.to_thread(cli, "swarm", "timeline", second["batch"])
    assert timeline["parent"] == {
        "kind": "goal", "id": goal["id"], "round": 2, "start_sequence": second["at"],
    }
    capped = await asyncio.to_thread(cli, "goal", "run", result["goal"]["at"], "--session", session)
    assert capped == result and len(seen) == before + new_requests


@pytest.mark.skipif(os.name != "posix", reason="cuts the goal coordinator at an exact journal boundary")
@pytest.mark.parametrize("cut_at", [
    "charged_reply", "changed_saved_reply", "queued_reply", "member_result", "verified_round", "changed_candidate",
])
async def test_goal_recovers_finished_candidate_without_a_provider(plan_host, candidate, cut_at):
    workspace, _, model, transport, command, env = plan_host
    cli, assignment, checkout, _, entered = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = (await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200"))["budget_id"]

    def answer(body):
        if receipt := transport.native_feedback(body["messages"], "repair"):
            assert receipt[-1][1] and (checkout / "answer.py").read_text() == "value = 2\n"
            return "Candidate addresses the plan. GOAL_COMPLETE"
        return "repair", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}

    model.answer = answer
    cut = """\
import os, signal, sys
from wairu.cli.main import app
from wairu.sessions import goal_runner
from wairu.sessions.swarm_receipts import SwarmReceipts

boundary = sys.argv.pop(1)
record = SwarmReceipts.record

def stop(*args):
    os.kill(os.getpid(), signal.SIGKILL)

async def before_publication(self, command, kind, body, **options):
    if kind == 'member.result' and body['result']['ok'] and self.goal_at is not None:
        stop()
    return await record(self, command, kind, body, **options)

if boundary in ('charged_reply', 'changed_saved_reply', 'queued_reply'):
    from llmcore.sessions.manager import SessionManager

    save = SessionManager.save_session_if_input
    async def before_session_save(self, session, pin):
        if session.id.startswith('swarm-') and any(message.role == 'tool' for message in session.messages):
            stop()
        return await save(self, session, pin)
    SessionManager.save_session_if_input = before_session_save
elif boundary == 'member_result':
    SwarmReceipts.record = before_publication
else:
    goal_runner.settle_round = stop
app()
"""
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", cut, cut_at, *command[1:], "goal", "run", str(goal["at"]), "--session", session,
        "--rounds", "1", "--verify-rounds", "--route", f"deepseek/{transport.MODEL}", "--budget", budget,
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), 60)
        assert child.returncode == -signal.SIGKILL, (out + err).decode(errors="replace")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()

    pending = _goal_snapshot(plan_host, session)
    round_ = pending["execution"]["round"]
    assert round_["state"] == "pending"
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    batch = round_["batch"]
    original = await asyncio.to_thread(cli, "swarm", "status", batch)
    saved_reply = cut_at in {"charged_reply", "changed_saved_reply", "queued_reply"}
    if saved_reply:
        [member] = original["members"]
        assert member["state"] == "started" and not member.get("retained_completion") and not entered.exists()
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM card_native_completions").fetchone()[0] == 1
    elif cut_at == "member_result":
        from wairu.sessions.swarm_recovery_view import format_swarm_recovery

        assert original["members"][0]["retained_completion"] and not entered.exists()
        recovery = await asyncio.to_thread(cli, "swarm", "recovery", batch)
        assert not recovery["choices"] and recovery["goal"]["id"] == goal["id"]
        assert f"wairu goal run AT --session {session}" in format_swarm_recovery(recovery)
        with journal.transaction() as db:
            [saved] = db.execute("SELECT payload FROM swarm_completed_members WHERE batch=?", (batch,))
            exact = json.loads(saved["payload"])["result"]
    else:
        assert original["coding_result_sealed"] and entered.read_text().splitlines() == ["checked"]
        exact = original["members"][0]["result"]
    requests = len(model.requests)
    ledger = (await asyncio.to_thread(cli, "budget", "show", budget, "--attempts"))["attempts"]
    assert len(ledger) == 2 and all(row["state"] == "settled" for row in ledger)
    assert (checkout / "answer.py").read_text() == "value = 2\n"
    changed = cut_at == "changed_candidate"
    if changed or cut_at == "changed_saved_reply":
        (checkout / "answer.py").write_text("value = 7\n")

    profile = Path(command[2])
    profile.write_text(profile.read_text().replace(f'api_key="{transport.KEY}"\n', ""))
    recover = """\
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import app
from wairu.sessions import goal_runner

def offline(*args, **kwargs):
    raise ValueError('Goal recovery tried to initialize a provider')

ProviderManager._initialize_configured_provider = offline
goal_runner.goal_model_client = offline
app()
"""
    recover_args = ["-c", recover, *command[1:], "goal", "run", str(pending["at"]), "--session", session]
    if cut_at == "queued_reply":
        queued = """\
import asyncio, json, os, sys
from pathlib import Path
from uuid import uuid4
from llmcore.providers.manager import ProviderManager
from wairu.sessions import goal_runner
from wairu.sessions.foreground_goals import ForegroundGoalDriver
from wairu.sessions.goal_run_requests import goal_run_status, next_goal_run, queue_goal_run
from wairu.sessions.journal import default_journal
from wairu.sessions.verified_goals import goal_view, read_verified_goal

def offline(*args, **kwargs):
    raise AssertionError('Queued recovery tried to initialize a model provider')

ProviderManager._initialize_configured_provider = offline
goal_runner.goal_model_client = offline
journal, workspace = default_journal(), os.getcwd()
profile, session, at = sys.argv[1:]
command_id = uuid4().hex
queue_goal_run(journal, workspace, session, command_id, int(at), {
    'limit': None, 'route': None, 'budget': None, 'verify_rounds': False,
    'fresh_rounds': False, 'deadline_seconds': None,
})

async def resume():
    runner = ForegroundGoalDriver(journal, workspace, session, config_path=Path(profile), local_idle=lambda: True)
    await runner.arm_queued(next_goal_run(journal, workspace, session))
    await runner.task
    assert runner.view['state'] == 'ready_for_review', runner.view
    assert goal_run_status(journal, workspace, session, command_id)['state'] == 'admitted'
    print(json.dumps({'outcome': runner.view['state'], 'goal': goal_view(read_verified_goal(journal, workspace, session))}))

asyncio.run(resume())
"""
        recover_args = ["-c", queued, str(profile), session, str(pending["at"])]
    if cut_at == "changed_saved_reply":
        code, expired, output, error = await asyncio.to_thread(
            transport.invoke, sys.executable, recover_args, env, workspace, 45,
        )
        assert code == 1 and not expired, (output + error).decode(errors="replace")
        assert json.loads(output)["reason"] == "The goal worktree differs from the saved request"
        assert not entered.exists() and (checkout / "answer.py").read_text() == "value = 7\n"
        assert await asyncio.to_thread(cli, "swarm", "status", batch) == original
        assert (await asyncio.to_thread(cli, "budget", "show", budget, "--attempts"))["attempts"] == ledger
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM card_native_completions").fetchone()[0] == 1
        (checkout / "answer.py").write_text("value = 2\n")
    code, expired, output, error = await asyncio.to_thread(
        transport.invoke, sys.executable, recover_args, env, workspace, 45,
    )
    assert code == int(changed) and not expired, (output + error).decode(errors="replace")
    recovered = json.loads(output)
    finished = recovered["goal"]["execution"]["round"]
    assert recovered["outcome"] == ("blocked" if changed else "ready_for_review")
    assert recovered["goal"]["state"] == "active"
    assert finished["batch"] == batch and finished["generation"] == 1
    assert finished["verification"]["state"] == ("candidate_changed" if changed else "passed")
    if changed:
        assert finished["blocker"]["code"] == "candidate_changed"
        assert (checkout / "answer.py").read_text() == "value = 7\n"
    assert entered.read_text().splitlines() == ["checked"] and len(model.requests) == requests
    if saved_reply:
        for charge in ledger:
            charge.pop("completion_saved", None)
    assert (await asyncio.to_thread(cli, "budget", "show", budget, "--attempts"))["attempts"] == ledger
    saved = await asyncio.to_thread(cli, "swarm", "status", batch)
    if saved_reply:
        result = saved["members"][0]["result"]
        assert result["summary"] == "Candidate addresses the plan."
        assert result["worktree_writes"] == 1
        assert result["worktree_checkpoint"]["content_sha256"] == finished["verification"]["content_sha256"]
    else:
        assert saved["members"][0]["result"] == exact
    if saved_reply or cut_at == "member_result":
        timeline = await asyncio.to_thread(cli, "swarm", "timeline", batch)
        [publication] = [row for row in timeline["batch_events"] if "retained_completion" in row]
        assert publication["generation"] == 1 and publication["retained_completion"]["settled_from"] == original["through_seq"]


async def test_goal_run_pause_disarms_even_if_resumed_during_work(plan_host, candidate):
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, _, _, _ = candidate
    session, goal = await _track_goal(plan_host, assignment)
    budget = await asyncio.to_thread(cli, "budget", "create", "--usd", "1", "--max-output-tokens", "200")
    entered, released = Event(), Event()

    def answer(body):
        latest = [m["content"] for m in body["messages"] if m["role"] == "user" and "Accepted plan:" in m["content"]][-1]
        assert "Round 1 of 2" in latest
        entered.set()
        assert released.wait(15)
        return "Report progress. GOAL_COMPLETE"

    model.answer = answer
    run = await asyncio.create_subprocess_exec(
        *command, "goal", "run", str(goal["at"]), "--session", session, "--rounds", "2",
        "--route", f"deepseek/{transport.MODEL}", "--budget", budget["budget_id"],
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        waiting = asyncio.create_task(asyncio.to_thread(entered.wait, 15))
        exited = asyncio.create_task(run.wait())
        try:
            await asyncio.wait({waiting, exited}, return_when=asyncio.FIRST_COMPLETED)
            if run.returncode is not None:
                pytest.fail((await run.communicate())[1].decode())
            assert await waiting
        finally:
            exited.cancel()
        pending = await asyncio.to_thread(cli, "goal", "status", "--session", session)
        paused = await asyncio.to_thread(cli, "goal", "pause", pending["at"], "--session", session)
        assert paused["state"] == "paused"
        resumed = await asyncio.to_thread(cli, "goal", "resume", paused["at"], "--session", session)
        assert resumed["state"] == "active"
    finally:
        released.set()
        stdout, stderr = await asyncio.wait_for(run.communicate(), timeout=15)
    assert run.returncode == 0, stderr.decode()
    result = json.loads(stdout)
    assert result["outcome"] == "disarmed"
    round_ = result["goal"]["execution"]["round"]
    assert round_["ordinal"] == 1 and round_["state"] == "settled"
    config = Path(command[-1])
    original = await asyncio.to_thread(config.read_text)
    try:
        await asyncio.to_thread(
            config.write_text, original + '\n[wairu.subagents]\nallow_tools=["read_file_lines", "edit_file"]\n',
        )
        changed = await asyncio.to_thread(cli, "goal", "run", result["goal"]["at"], "--session", session, code=2)
        assert "original goal runner route" in changed
    finally:
        await asyncio.to_thread(config.write_text, original)
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        reopened = (await _prompt(connection, session, "/goal status")).field_meta["wairu.dev/goal"]
        assert reopened == {key: value for key, value in result["goal"].items() if key != "objective"}
        await _prompt(connection, session, "/plan on")
    stale = await asyncio.to_thread(cli, "goal", "run", result["goal"]["at"], "--session", session, code=2)
    assert "current accepted plan revision" in stale
    assert (await asyncio.to_thread(cli, "goal", "status", "--session", session))["execution"]["round"] == round_


@pytest.mark.skipif(os.name != "posix", reason="exercises a real AVUI terminal and independent verifier process")
async def test_verified_goal_requires_current_receipts_across_cli_editor_and_terminal(plan_host, candidate):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, _, transport, command, env = plan_host
    cli, assignment, checkout, state, entered = candidate
    session_id, goal = await _track_goal(plan_host, assignment, check_model_claim=True)

    async def goal_cli(*args, code=0):
        return await asyncio.to_thread(cli, "goal", *args, "--session", session_id, code=code)

    async def git_verify(head, code=0, round_id=None):
        args = ["worktree", "verify-profile", assignment["assignment"], "--base", assignment["base"], "--head", head]
        if round_id:
            args.extend(("--round-id", round_id))
        return await asyncio.to_thread(cli, *args, code=code)

    base = assignment["base"]
    failed_head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 0\n")
    failed_round = await git_verify(failed_head, code=1)
    assert failed_round["state"] == "failed"
    failed = await goal_cli("complete", goal["at"], base, failed_head, code=1)
    assert failed["state"] == "active" and failed["evidence"] == failed_round

    passing_head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 2\n")
    stale = await goal_cli("complete", failed["at"], base, failed_head, code=2)
    assert "Assignment head changed" in stale

    await asyncio.to_thread(state.write_text, "hold")
    await asyncio.to_thread(entered.unlink)
    running = await asyncio.create_subprocess_exec(
        *command, "worktree", "verify-profile", assignment["assignment"], "--base", base, "--head", passing_head,
        cwd=workspace, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )

    def pause_from_terminal(goal_at):
        with Peer(
            [*command, "run", "--engine", "lite", "--record-turns", "--session", session_id, "--tui-backend", "avui",
             "--provider", "deepseek", "--model", transport.MODEL],
            {**env, "TERM": "xterm-256color"}, workspace, 30, workspace.parent / "goal-terminal.log",
        ) as terminal:
            terminal.terminal(b"Enter sends")
            terminal.send(b"/goal status\r")
            terminal.terminal(b"Verification unconfirmed")
            terminal.send(f"/goal pause {goal_at}\r".encode())
            terminal.terminal(b"Goal paused")
            terminal.send(b"/quit\r")
            assert terminal.process.wait(timeout=12) == 0

    try:
        async with asyncio.timeout(15):
            while not await asyncio.to_thread(entered.exists):
                assert running.returncode is None
                await asyncio.sleep(0.03)
        incomplete = await goal_cli("complete", failed["at"], base, passing_head, code=1)
        assert incomplete["state"] == "active" and incomplete["evidence"]["state"] == "unconfirmed"
        await asyncio.to_thread(pause_from_terminal, incomplete["at"])
        paused = await goal_cli("status")
        assert paused["state"] == "paused" and paused["at"] > incomplete["at"] and running.returncode is None
        denied = await goal_cli("complete", paused["at"], base, passing_head, code=2)
        assert "not active" in denied
    finally:
        await asyncio.to_thread(state.write_text, "pass")
        output, errors = await asyncio.wait_for(running.communicate(), timeout=15)
    assert running.returncode == 0, errors.decode()
    first_pass = json.loads(output)
    assert first_pass["state"] == "passed"

    reopened = EditorClient(workspace)
    async with connect(reopened) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        restored = await _prompt(connection, session_id, "/goal status")
        assert restored.field_meta["wairu.dev/goal"]["state"] == "paused"
        resumed = await _prompt(connection, session_id, f"/goal resume {paused['at']}")
        active = resumed.field_meta["wairu.dev/goal"]
        assert active["state"] == "active"

    await asyncio.to_thread(state.write_text, "fail")
    second_failure = await git_verify(passing_head, code=1, round_id=uuid4().hex)
    latest = await goal_cli("complete", active["at"], base, passing_head, code=1)
    assert latest["state"] == "active" and latest["evidence"] == second_failure
    assert latest["evidence"]["round"] != first_pass["round"]
    assert [row["state"] for row in latest["evidence"]["checks"]] == ["passed", "failed"]

    await asyncio.to_thread(state.write_text, "pass")
    settled = await git_verify(passing_head, round_id=uuid4().hex)
    completed = await goal_cli("complete", latest["at"], base, passing_head)
    assert completed["state"] == "completed" and completed["evidence"] == settled
    assert completed["id"] == goal["id"]
    assert completed["assignment"] == assignment["assignment"]
    assert completed["profile_sha256"] == assignment["verification_profile"]["sha256"]
    assert await goal_cli("status") == completed
    assert (workspace / "answer.py").read_text() == "value = 1\n"


@pytest.mark.skipif(os.name != "posix", reason="exercises a real AVUI terminal")
async def test_waiver_survives_reconnect_but_cannot_cover_a_new_round_or_worktree_review(plan_host, candidate):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, _, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    session_id, goal = await _track_goal(plan_host, assignment)
    assignment_id, base = assignment["assignment"], assignment["base"]
    head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 0\n")
    verify = ("worktree", "verify-profile", assignment_id, "--base", base, "--head", head)
    first = await asyncio.to_thread(cli, *verify, code=1)

    async def goal_cli(*args, code=0):
        return await asyncio.to_thread(cli, "goal", *args, "--session", session_id, code=code)

    observed = await goal_cli("complete", goal["at"], base, head, code=1)
    passing_check = await goal_cli("waive", observed["at"], "syntax", "Extra waiver", code=2)
    assert "non-passing required check" in passing_check
    reason = "Accept this behavior in the fixture's explicitly reviewed candidate."
    waived = await goal_cli("waive", observed["at"], "behavior", reason)
    waiver = waived["waivers"]["behavior"]
    assert waiver["reviewed_at"] == observed["at"] and waiver["at"] == waived["at"]
    assert waiver["basis"]["head"] == head and waiver["basis"]["round"] == first["round"]
    assert waiver["basis"]["check"] == first["checks"][1] and waiver["reason"] == reason
    assert waiver["operator_uid"] == (os.geteuid() if hasattr(os, "geteuid") else None)

    client = EditorClient(workspace)
    async with connect(client) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        status = await _prompt(connection, session_id, "/goal status")
        assert status.field_meta["wairu.dev/goal"]["waivers"]["behavior"] == waiver
        assert f"waiver #{waiver['at']}" in _messages(client, "agent_message_chunk")

    second = await asyncio.to_thread(cli, *verify, "--round-id", uuid4().hex, code=1)
    stale = await goal_cli("waive", waived["at"], "behavior", "Try using the old evidence", code=2)
    assert "evidence changed" in stale
    refreshed = await goal_cli("complete", waived["at"], base, head, code=1)
    assert refreshed["state"] == "active" and refreshed["evidence"] == second

    client = EditorClient(workspace)
    async with connect(client) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        await _prompt(connection, session_id, "/goal status")
        assert "earlier waiver" in _messages(client, "agent_message_chunk")
        renewed = await _prompt(connection, session_id, f"/goal waive {refreshed['at']} behavior {reason}")
        renewed = renewed.field_meta["wairu.dev/goal"]
        assert renewed["waivers"]["behavior"]["basis"]["round"] == second["round"]

    revoked = await goal_cli("revoke-waiver", renewed["at"], "behavior")
    review = await goal_cli("complete", revoked["at"], base, head, code=1)
    assert review["state"] == "active" and not review["waivers"]

    def waive_from_terminal():
        with Peer(
            [*command, "run", "--engine", "lite", "--record-turns", "--session", session_id, "--tui-backend", "avui",
             "--provider", "deepseek", "--model", transport.MODEL],
            {**env, "TERM": "xterm-256color"}, workspace, 30, workspace.parent / "waiver-terminal.log",
        ) as terminal:
            terminal.terminal(b"Enter sends")
            terminal.send(f"/goal waive {review['at']} behavior {reason}\r".encode())
            terminal.terminal(b"waiver #")
            terminal.send(b"/quit\r")
            assert terminal.process.wait(timeout=12) == 0

    await asyncio.to_thread(waive_from_terminal)
    final_waiver = await goal_cli("status")
    assert final_waiver["waivers"]["behavior"]["reason"] == reason
    completed = await goal_cli("complete", final_waiver["at"], base, head)
    assert completed["state"] == "completed" and completed["evidence"] == second
    assert completed["completion"] == {"state": "waived", "criteria": [
        second["checks"][0], {"name": "behavior", "state": "waived", "waiver_at": final_waiver["at"]},
    ]}
    denied = await asyncio.to_thread(cli, "worktree", *approval_args(assignment_id, base, head), code=2)
    assert "latest verifier profile round" in denied

    history = await goal_cli("history", waiver["at"])
    events = {row["at"]: row for row in history["events"]}
    assert events[renewed["at"]]["decision"] == renewed["waivers"]["behavior"]
    assert events[revoked["at"]]["decision"]["waiver_at"] == renewed["at"]
    assert events[completed["at"]]["completion"] == completed["completion"]
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, f"/goal history {waiver['at']}")
        assert result.field_meta["wairu.dev/goalHistory"] == history
