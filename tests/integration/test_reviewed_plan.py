"""Exercise native plan review, the read-only boundary, and resumed editor decisions."""

import asyncio
import json
import os
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    acp,
)
from wairu.sessions.journal import SessionJournal
from wairu.sessions.session_plans import read_plan

DRAFT = "# Update the answer\n\nChange answer.py and run its checks.\n"
REVISED = DRAFT + "\nVerify the value is exactly 2.\n"
FORGED = {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}


@pytest.fixture
def plan_host(tmp_path, monkeypatch, request):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as transport

    workspace = tmp_path / "home"
    config = tmp_path / "wairu.toml"

    class Model:
        def __init__(self):
            self.requests = []
            self.failures = []
            self.lock = Lock()
            self.answer = None

    model = Model()
    with transport.serve(model) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        if (pythonpath := os.environ.get("PYTHONPATH")) is not None:
            env["PYTHONPATH"] = pythonpath
        config_source = config.read_text() + f'[wairu]\ndefault_provider="deepseek"\ndefault_model="{transport.MODEL}"\n'
        config_source += '[wairu.hooks]\nsession_start="touch startup"\n'
        if getattr(request, "param", None) != "without-tool-hooks":
            config_source += 'pre_tool="touch before-tool"\npost_tool="touch after-tool"\n'
        config.write_text(config_source)
        (workspace / "answer.py").write_text("value = 1\n")
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config)]

        def connect(client):
            return acp.spawn_agent_process(
                client, *command, "acp",
                cwd=workspace, env=env, use_unstable_protocol=True,
            )

        yield workspace, connect, model, transport, command, env
        assert not model.failures


async def test_reviewed_plan_survives_editor_restart_and_fences_native_effects(plan_host):
    workspace, connect, model, transport, _, _ = plan_host
    target = workspace / "answer.py"
    primary = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Plan review fixture"
        catalog = {row["function"]["name"]: row["function"]["parameters"] for row in body.get("tools", [])}
        names = set(catalog)
        primary.append(names)
        attempt = len(primary)

        def require_feedback(call_id, expected):
            exchange = transport.native_feedback(messages, call_id)
            if len(exchange) != 2 or expected not in exchange[1][1]:
                raise ValueError(f"Expected native feedback for {call_id}: {exchange}")

        if attempt <= 6:
            if not {"submit_plan", "read_file_lines"}.issubset(names) or names - {
                "list_dir", "glob", "grep", "read_file_lines", "submit_plan",
            }:
                raise ValueError(f"Unexpected planning tool catalog: {names}")
            if attempt == 1:
                return "forged-patch", "patch_file", FORGED
            if attempt == 2:
                return "read-answer", "read_file_lines", {"path": "answer.py"}
            if attempt == 3:
                require_feedback("read-answer", "value = 1")
                return "first-plan", "submit_plan", {"markdown": DRAFT}
            if attempt == 4:
                require_feedback("first-plan", "revision")
                return "forged-shell", "run_command", {"command": "touch unauthorized"}
            if attempt == 5:
                if "Verify the exact value" not in json.dumps(messages):
                    raise ValueError("The operator's review feedback was omitted")
                return "revised-plan", "submit_plan", {"markdown": REVISED}
            if attempt == 6:
                require_feedback("revised-plan", "revision")
                return "The revised plan is ready."
        if "patch_file" not in names or "submit_plan" in names:
            raise ValueError("Expected ordinary execution after exact acceptance")
        assert catalog["todo_write"]["required"] == ["todos"]
        if attempt == 7:
            if "Accepted plan revision" not in json.dumps(messages) or "exactly 2" not in json.dumps(messages):
                raise ValueError("Execution did not receive the exact accepted plan")
            return "approved-patch", "patch_file", FORGED
        if attempt == 8:
            require_feedback("approved-patch", "revision")
            return "Implemented the reviewed plan."
        raise ValueError("Unexpected model request")

    model.answer = answer
    entry = EditorClient(workspace)
    async with connect(entry) as (connection, _):
        session_id = await _new(connection, workspace)
        result = await _prompt(connection, session_id, "/plan on")
        assert result.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert not model.requests

    reviewer = EditorClient(workspace)
    async with connect(reviewer) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        blocked = await _prompt(connection, session_id, "Attempt to write while planning.")
        assert blocked.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert "outside the advertised catalog" in _messages(reviewer, "agent_message_chunk")
        result = await _prompt(connection, session_id, "Plan an update to the answer.")
        first = result.field_meta["wairu.dev/plan"]
        assert first["state"] == "review" and not reviewer.permissions
        assert _messages(reviewer, "agent_message_chunk").count("outside the advertised catalog") == 2
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    plan = read_plan(journal, str(workspace), session_id)
    assert plan["markdown"] == DRAFT and plan["turn"] == result.field_meta["wairu.dev/turnId"]
    assert target.read_text() == "value = 1\n"
    assert not any((workspace / name).exists() for name in ("startup", "before-tool", "after-tool", "unauthorized"))
    assert not [event for event in journal.replay(str(workspace), "coding", plan["turn"])
                if event["kind"] == "effect.started"]

    reviser = EditorClient(workspace)
    async with connect(reviser) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        revise = f"/plan revise {first['revision']} {first['digest']} Verify the exact value"
        result = await _prompt(connection, session_id, revise)
        assert result.field_meta["wairu.dev/plan"]["state"] == "changes_requested"
        result = await _prompt(connection, session_id, "Revise the plan.")
        second = result.field_meta["wairu.dev/plan"]
        assert second["revision"] > first["revision"] and second["state"] == "review"
        await _prompt(connection, session_id, "/plan show")
        assert "+Verify the value is exactly 2." in _messages(reviser, "agent_message_chunk")
        with pytest.raises(acp.RequestError):
            await _prompt(connection, session_id, f"/plan accept {first['revision']} {first['digest']}")
        result = await _prompt(connection, session_id, f"/plan accept {second['revision']} {second['digest']}")
        assert result.field_meta["wairu.dev/plan"]["state"] == "accepted"
        assert len(primary) == 6 and not reviser.permissions and target.read_text() == "value = 1\n"

    implementer = EditorClient(workspace)
    async with connect(implementer) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, "Implement the accepted plan.")
        assert result.stop_reason == "end_turn"
    assert [request.title for request in implementer.permissions] == ["patch_file"]
    assert target.read_text() == "value = 2\n" and len(primary) == 8


async def test_planning_checks_native_feedback_before_recording_a_turn(plan_host):
    workspace, connect, model, _, command, _ = plan_host
    config = Path(command[2])
    source = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, source.replace('tool_loop="coding"', 'tool_loop="coding"\ntool_role="off"'))
    client = EditorClient(workspace)
    async with connect(client) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, "/plan on")
        with pytest.raises(acp.RequestError) as failure:
            await _prompt(connection, session_id, "Plan without native tool feedback.")
        assert "planning_unavailable" in failure.value.data["message"]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    assert not journal.streams(str(workspace), "coding") and not model.requests
    assert read_plan(journal, str(workspace), session_id)["state"] == "drafting"

    await asyncio.to_thread(config.write_text, source)
    model.answer = lambda _body: "Planning is available."
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        retried = await _prompt(connection, session_id, "Try the planning route again.")
        assert retried.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert retried.field_meta["wairu.dev/turnId"]


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX terminal")
def test_review_an_existing_plan_from_an_avui_terminal(plan_host):
    pytest.importorskip("avui")
    from replacement_interactive import Peer

    workspace, _, model, transport, command, env = plan_host
    command = [
        *command, "run", "--engine", "lite", "--record-turns", "--session", "terminal-plan",
        "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL,
    ]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    criteria = [{"id": "compile", "description": "The updated file compiles.", "checks": ["syntax"]}]

    def answer(body):
        if transport.TITLE in json.dumps(body["messages"]) and not body.get("tools"):
            return "Terminal plan fixture"
        names = {row["function"]["name"] for row in body.get("tools", [])}
        if "submit_plan" not in names or "patch_file" in names:
            raise ValueError(f"Unexpected terminal planning catalog: {names}")
        if not transport.native_feedback(body["messages"], "terminal-draft"):
            return "terminal-draft", "submit_plan", {"markdown": DRAFT, "criteria": criteria}
        return "The terminal draft is ready."

    model.answer = answer
    terminal_env = {**env, "TERM": "xterm-256color"}
    with Peer(command, terminal_env, workspace, 45, workspace.parent / "plan-open.log") as terminal:
        terminal.terminal(b"Enter sends")
        terminal.send(b"/plan on\r")
        terminal.terminal(b"Plan mode is active")
        terminal.send(b"Plan the work.\r")
        terminal.terminal(b"The terminal draft is ready.")
        review = read_plan(journal, str(workspace), "terminal-plan")
        assert review["state"] == "review" and review["criteria"] == criteria
        terminal.send(b"/quit\r")
        assert terminal.process.wait(timeout=12) == 0

    with Peer(command, terminal_env, workspace, 45, workspace.parent / "plan-reopen.log") as terminal:
        terminal.terminal(b"Enter sends")
        terminal.send(b"/plan show\r")
        terminal.terminal(b"Change answer.py and run its checks.")
        terminal.terminal(b"Acceptance criteria")
        terminal.terminal(b"checks syntax")
        terminal.send(f"/plan accept {review['revision']} {review['digest']}\r".encode())
        terminal.terminal(b"Plan accepted")
        terminal.send(b"/quit\r")
        assert terminal.process.wait(timeout=12) == 0
    accepted = read_plan(journal, str(workspace), "terminal-plan")
    assert accepted["digest"] == review["digest"] and accepted["state"] == "accepted"
    assert accepted["criteria"] == criteria
