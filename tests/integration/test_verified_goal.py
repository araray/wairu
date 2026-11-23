"""Bind a reviewed plan to actual Git verifier receipts across clients."""

import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from tests.integration.test_acp_recorded import EditorClient, _initialize, _new, _prompt, acp
from tests.integration.test_managed_worktrees import git, write_commit
from tests.integration.test_reviewed_plan import DRAFT
from tests.integration.test_reviewed_plan import plan_host as plan_host

_VERIFIER = """\
import sys
import time
from pathlib import Path

state, entered = map(Path, sys.argv[1:])
entered.touch()
while state.read_text() == "hold":
    time.sleep(0.02)
assert state.read_text() == "pass" and Path("answer.py").read_text() == "value = 2\\n"
"""


@pytest.fixture
def candidate(plan_host):
    workspace, _, _, transport, command, env = plan_host
    git(workspace, "init", "-q", "-b", "main")
    git(workspace, "config", "user.name", "Goal Fixture")
    git(workspace, "config", "user.email", "goal@example.invalid")
    (workspace / "check.py").write_text(_VERIFIER)
    git(workspace, "add", "answer.py", "check.py")
    git(workspace, "commit", "-qm", "base")

    state, entered = workspace.parent / "state", workspace.parent / "entered"
    state.write_text("pass")
    profile = workspace.parent / "profile.toml"
    checks = [
        ("syntax", [sys.executable, "-c", "compile(open('answer.py').read(), 'answer.py', 'exec')"]),
        ("behavior", [sys.executable, "check.py", str(state), str(entered)]),
    ]
    profile.write_text("version = 1\n" + "".join(
        f'\n[[checks]]\nname = "{name}"\nargv = {json.dumps(argv)}\ntimeout_seconds = 30\n'
        for name, argv in checks
    ))

    def cli(*args, code=0):
        status, expired, output, errors = transport.invoke(
            Path(command[0]), [*command[1:], *map(str, args)], env, workspace, 30,
        )
        assert not expired and status == code, (output + errors).decode(errors="replace")
        return json.loads(output) if status in (0, 1) else errors.decode()

    checkout = workspace.parent / "candidate"
    assignment = cli("worktree", "create", checkout, "--target", "main", "--owns", "answer.py",
                     "--verifier-profile", profile)
    return cli, assignment, checkout, state, entered


@pytest.mark.skipif(os.name != "posix", reason="exercises a real AVUI terminal and independent verifier process")
async def test_verified_goal_requires_current_receipts_across_cli_editor_and_terminal(plan_host, candidate):
    from replacement_interactive import Peer

    pytest.importorskip("avui")
    workspace, connect, model, transport, command, env = plan_host
    cli, assignment, checkout, state, entered = candidate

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
        # A provider's completion claim leaves the durable goal untouched.
        await _prompt(connection, session_id, "Report whether the goal is complete.")
        status = await _prompt(connection, session_id, "/goal status")
        assert status.field_meta["wairu.dev/goal"] == goal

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
