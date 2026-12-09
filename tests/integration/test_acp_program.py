"""Drive editor-owned and native program edits through ACP and a native SDK."""

import asyncio
import json
import os
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_acp_recorded import (
    EditHandoffClient,
    EditorClient,
    VersionedEditClient,
    _initialize,
    _new,
    _prompt,
    _turn,
    acp,
    schema,
)
from tests.integration.test_coding_program import CALL_ID, PROMPT
from tests.integration.test_coding_program import sandbox as sandbox
from wairu.sessions.workflows import Workflows

SOURCE = """\
seen = tools.read_file_lines(path="answer.py")
tools.patch_file(path="answer.py", old_string="value = 1", new_string="value = 2")
return {"seen": seen["text"]}
"""


@pytest.fixture
def program_editor(tmp_path, monkeypatch, sandbox):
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
            self.primary = []
            self.reply = None

        def answer(self, body):
            messages = body["messages"]
            if transport.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Editor program fixture"
            self.primary.append(body)
            tools = {row["function"]["name"] for row in body.get("tools", [])}
            if len(self.primary) == 1:
                if "run_program" not in tools:
                    raise ValueError("ACP did not offer the native program tool")
                return CALL_ID, "run_program", {
                    "path": ".", "source": SOURCE,
                    "tools": ["files.read_file_lines", "files.patch_file"], "max_calls": 2,
                }
            exchange = transport.native_feedback(messages, CALL_ID)
            if len(self.primary) != 2 or len(exchange) != 2 or exchange[0] != ("call", "run_program"):
                raise ValueError("The original native program did not settle exactly once")
            self.reply = exchange[1][1]
            return "Processed the program result."

    model = Model()
    with transport.serve(model) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        if (pythonpath := os.environ.get("PYTHONPATH")) is not None:
            env["PYTHONPATH"] = pythonpath
        config.write_text(
            config.read_text()
            + f'program_tools=true\n[wairu]\ndefault_provider="deepseek"\ndefault_model="{transport.MODEL}"\n',
        )
        (workspace / "answer.py").write_text("value = 1\n")

        def connect(client, *flags):
            return acp.spawn_agent_process(
                client, str(Path(sys.executable).with_name("wairu")), "--config", str(config), "acp", *flags,
                cwd=workspace, env=env, use_unstable_protocol=True,
            )

        yield workspace, connect, model
        assert not model.failures


@pytest.mark.parametrize("dirty", [False, True], ids=["native-edit", "dirty-buffer"])
async def test_acp_program_respects_the_editor_buffer(program_editor, dirty):
    workspace, connect, model = program_editor
    client = EditorClient(workspace, dirty=dirty)
    async with connect(client) as (connection, _):
        session_id = await _new(connection, workspace)
        result = await _prompt(connection, session_id, PROMPT)
        assert result.stop_reason == "end_turn"
    turn = _turn(workspace, session_id)
    assert turn.program_editor_mode == "buffer" and turn.closed
    [run] = Workflows(turn.journal, workspace).list(5)
    assert run["plan"]["program_editor"] == "buffer" and run["plan"]["version"] == 14
    child = run["steps"]["program:2"]
    assert child["state"] == ("failed" if dirty else "succeeded")
    if dirty:
        assert "Editor buffer differs" in child["reason"]
        assert "Editor buffer differs" in model.reply
    assert (workspace / "answer.py").read_text() == ("value = 1\n" if dirty else "value = 2\n")
    assert client.buffer_reads == [str(workspace / "answer.py")]
    assert len(model.primary) == 2
    parent, patch = client.permissions
    metadata = patch.field_meta["wairu.dev/programApproval"]
    assert metadata == {
        "workflowId": run["id"], "step": "program:2", "digest": child["approval"],
        "parentToolCallId": parent.tool_call_id,
    }
    assert patch.tool_call_id != parent.tool_call_id
    assert any(
        update.tool_call_id == patch.tool_call_id and update.status == ("failed" if dirty else "completed")
        and update.field_meta["wairu.dev/programCall"]["parentToolCallId"] == parent.tool_call_id
        for _, update in client.updates if update.session_update == "tool_call_update"
    )


async def test_acp_program_edit_handoff_reuses_the_original_child_after_restart(program_editor):
    workspace, connect, model = program_editor
    target = workspace / "answer.py"
    client = EditHandoffClient(workspace, hold=True, hold_handoff=True)
    async with connect(client, "--edit-handoff") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.patch_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            assert turn.program_editor_mode == "handoff"
            store = Workflows(turn.journal, workspace)
            [run] = store.list(5)
            workflow = run["id"]
            child = run["steps"]["program:2"]
            assert child["state"] == "awaiting_approval" and child["request"]["editor"] == "handoff"
            await store.decide(workflow, child["approval"], True)
            await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
            [handoff] = client.handoffs
            assert handoff.tool_call_id == client.permissions[1].tool_call_id
            assert target.read_text() == "value = 1\n" and len(model.primary) == 1
            process.kill()
            await process.wait()
        finally:
            client.allow.set()
            client.verify.set()
            await asyncio.gather(work, return_exceptions=True)

    original = store.show(workflow)["steps"]["program:2"]
    assert original["state"] == "running" and original["approval"] == child["approval"]
    assert not _turn(workspace, session_id).results

    client_without_file_access = EditHandoffClient(workspace)
    async with connect(client_without_file_access) as (connection, _):
        await connection.initialize(protocol_version=1, client_capabilities=schema.ClientCapabilities())
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        parked = await _prompt(connection, session_id, "resume")
        assert parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_pending"
    assert len(model.primary) == 1
    assert not client_without_file_access.handoffs and target.read_text() == "value = 1\n"

    target.write_text("value = 2\n")
    dirty = EditHandoffClient(workspace, dirty=True)
    async with connect(dirty) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        unverified = await _prompt(connection, session_id, "resume")
        assert unverified.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_unverified"
    assert len(model.primary) == 1 and store.show(workflow)["steps"]["program:2"]["state"] == "running"

    resumed = EditHandoffClient(workspace, hold_handoff=True)
    async with connect(resumed) as (connection, _):
        await _initialize(connection, versioned=True)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        work = asyncio.create_task(_prompt(connection, session_id, "resume"))
        try:
            await asyncio.wait_for(resumed.handoff_ready.wait(), timeout=15)
            [confirmation] = resumed.handoffs
            assert confirmation.tool_call_id == handoff.tool_call_id
            assert confirmation.field_meta == handoff.field_meta
            assert store.show(workflow)["steps"]["program:2"]["state"] == "running"
            assert not resumed.permissions and len(model.primary) == 1
        finally:
            resumed.verify.set()
            result = await work
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == turn.id
    run = store.show(workflow)
    assert run["steps"]["program:2"]["recovery"] == "editor_acknowledged"
    assert run["steps"]["program"]["outputs"]["result"]["value"] == {"seen": "value = 1"}
    reply = json.loads(model.reply)
    assert reply["value"] == {"seen": "value = 1"}
    assert reply["state"] == "completed" and reply["count"] == 2
    assert _turn(workspace, session_id).closed and len(model.primary) == 2
    assert target.read_text() == "value = 2\n"


@pytest.mark.parametrize("conflict", [False, True], ids=["applied", "new-unsaved-draft"])
async def test_acp_program_uses_an_exact_versioned_edit_after_approval(program_editor, conflict):
    workspace, connect, model = program_editor
    target = workspace / "answer.py"
    client = VersionedEditClient(workspace, hold_apply=True)
    async with connect(client, "--edit-handoff") as (connection, _):
        session_id = await _new(connection, workspace, versioned=True)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.apply_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            store = Workflows(turn.journal, workspace)
            [run] = store.list(5)
            assert turn.program_editor_mode == "handoff"
            assert run["plan"]["version"] == 15 and run["plan"]["program_editor"] == "versioned"
            child = run["steps"]["program:2"]
            assert child["state"] == "running" and child["request"]["editor"] == "versioned"
            assert child["request"]["versioned"] == {"version": 1, "texts": ["value = 2\n"]}
            parent, patch = client.permissions
            [params] = client.apply_calls
            assert params == {
                "sessionId": session_id, "requestId": child["approval"], "toolCallId": patch.tool_call_id,
                "workflowId": run["id"], "step": "program:2", "parentToolCallId": parent.tool_call_id,
                "files": [{**child["request"]["proof"], "text": "value = 2\n"}],
            }
            assert target.read_bytes() == b"value = 1\n" and len(model.primary) == 1
            if conflict:
                client.buffers[str(target)] = "an unsaved draft"
        finally:
            client.apply_now.set()
        result = await work
    assert result.stop_reason == "end_turn" and not client.handoffs
    assert _turn(workspace, session_id).closed and len(model.primary) == 2
    steps = store.show(run["id"])["steps"]
    child = steps["program:2"]
    if conflict:
        assert child["state"] == "failed" and child["reason"] == "editor_revision_conflict"
        assert "editor_revision_conflict" in model.reply and not client.operations
        assert client.buffers[str(target)] == "an unsaved draft" and target.read_bytes() == b"value = 1\n"
    else:
        assert child["state"] == "succeeded" and child["recovery"] == "editor_acknowledged"
        assert steps["program"]["outputs"]["result"]["value"] == {"seen": "value = 1"}
        assert target.read_bytes() == b"value = 2\n" and len(client.operations) == 1


async def test_acp_program_versioned_edit_recovers_the_original_child_after_lost_reply(program_editor):
    workspace, connect, model = program_editor
    target = workspace / "answer.py"
    client = VersionedEditClient(workspace, hold_reply=True)
    async with connect(client, "--edit-handoff") as (connection, process):
        session_id = await _new(connection, workspace, versioned=True)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.applied.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            store = Workflows(turn.journal, workspace)
            [run] = store.list(5)
            workflow = run["id"]
            child = run["steps"]["program:2"]
            assert child["state"] == "running" and not turn.results
            assert target.read_bytes() == b"value = 2\n"
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    manual = EditHandoffClient(workspace)
    async with connect(manual) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        parked = await _prompt(connection, session_id, "resume")
        assert parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_pending"
    assert not manual.permissions and not manual.handoffs and len(model.primary) == 1
    assert store.show(workflow)["steps"]["program:2"] == child

    resumed = VersionedEditClient(workspace, operations=client.operations)
    async with connect(resumed) as (connection, _):
        await _initialize(connection, versioned=True)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        outcome = await _prompt(connection, session_id, "resume")
    assert outcome.stop_reason == "end_turn" and outcome.field_meta["wairu.dev/turnId"] == turn.id
    assert not resumed.permissions and not resumed.handoffs
    assert resumed.apply_calls == client.apply_calls and len(client.operations) == 1
    steps = store.show(workflow)["steps"]
    assert steps["program:2"]["approval"] == child["approval"]
    assert steps["program:2"]["recovery"] == "editor_acknowledged"
    assert steps["program"]["outputs"]["result"]["value"] == {"seen": "value = 1"}
    assert _turn(workspace, session_id).closed and len(model.primary) == 2
    assert target.read_bytes() == b"value = 2\n"
