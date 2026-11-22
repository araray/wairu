"""Drive the real ACP entry point with the independent official client."""

import asyncio
import os
import sys

import pytest

from tests.integration.test_interactive_coding import NEXT_PROMPT, PROMPT
from tests.integration.test_interactive_coding import workspace as coding_workspace
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal

acp = pytest.importorskip("acp")
schema = acp.schema
workspace = coding_workspace

_ENTRY = (
    "from pathlib import Path; from threading import Event; "
    "from tests.integration.test_interactive_coding import _interactive_host; "
    "_interactive_host(Path.cwd(), ['acp'], None, Event(), None, False, terminal=True)"
)


class EditorClient:
    def __init__(self, workspace, *, dirty=False, hold=False):
        self.workspace = workspace
        self.dirty = dirty
        self.hold = hold
        self.updates = []
        self.permissions = []
        self.buffer_reads = []
        self.patch_ready = asyncio.Event()
        self.allow = asyncio.Event()
        self.streaming = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, update))
        if update.session_update == "agent_message_chunk" and "Response in progress." in update.content.text:
            self.streaming.set()

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        self.permissions.append(tool_call)
        assert [option.option_id for option in options] == ["allow-once", "reject-once"]
        if tool_call.title == "patch_file":
            assert str(self.workspace / "answer.py") == tool_call.locations[0].path
            assert "+value = 2" in tool_call.content[0].content.text
            self.patch_ready.set()
            if self.hold:
                await self.allow.wait()
        return {"outcome": {"outcome": "selected", "optionId": "allow-once"}}

    async def read_text_file(self, session_id, path, **kwargs):
        self.buffer_reads.append(path)
        assert path == str(self.workspace / "answer.py")
        return {"content": "value = 'dirty editor buffer'\n" if self.dirty else (self.workspace / "answer.py").read_text()}


def _connection(workspace, client):
    return acp.spawn_agent_process(client, sys.executable, "-c", _ENTRY, cwd=workspace,
                                   env={**os.environ, "HOME": str(workspace)})


async def _initialize(connection):
    init = await asyncio.wait_for(connection.initialize(
        protocol_version=1, client_capabilities=schema.ClientCapabilities(
            fs=schema.FileSystemCapabilities(read_text_file=True),
        ),
    ), timeout=10)
    assert init.protocol_version == 1 and init.agent_capabilities.load_session


async def _new(connection, workspace):
    await _initialize(connection)
    result = await connection.new_session(cwd=str(workspace), mcp_servers=[])
    return result.session_id


async def _prompt(connection, session_id, text):
    return await asyncio.wait_for(connection.prompt(session_id, [schema.TextContentBlock(text=text)]), timeout=30)


def _turn(workspace, session_id):
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    [row] = [item for item in journal.streams(str(workspace), "coding") if item["parent"] == session_id]
    turn = CodingReceipts(journal, str(workspace), row["id"], parent=session_id)
    turn.load()
    return turn


def _messages(client, kind):
    return "".join(update.content.text for _, update in client.updates if update.session_update == kind)


async def test_acp_applies_one_approved_edit_and_replays_after_restart(workspace):
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        with pytest.raises(acp.RequestError) as outside:
            await connection.new_session(cwd=str(workspace.parent), mcp_servers=[])
        assert outside.value.code == -32602
        result = await _prompt(connection, session_id, PROMPT)
        assert result.stop_reason == "end_turn"
    turn = _turn(workspace, session_id)
    assert turn.opened["editor_buffer_guard"] is True and turn.closed["response"] == "Verified the edit."
    assert client.buffer_reads == [str(workspace / "answer.py")]
    assert _messages(client, "agent_message_chunk") == "Verified the edit."
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    patch_call = next(tool.tool_call_id for tool in client.permissions if tool.title == "patch_file")
    assert any(update.session_update == "tool_call_update" and update.tool_call_id == patch_call
               and update.status == "completed" for _, update in client.updates)

    replay = EditorClient(workspace)
    async with _connection(workspace, replay) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
    assert _messages(replay, "user_message_chunk") == PROMPT
    assert _messages(replay, "agent_message_chunk") == "Verified the edit."
    assert not replay.permissions and (workspace / "requests").read_text().splitlines() == ["request"] * 4


async def test_editor_dirty_buffer_is_checked_even_after_other_client_approves(workspace):
    (workspace / "acp-dirty").touch()
    client = EditorClient(workspace, dirty=True, hold=True)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.patch_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            host = HostService(turn.journal, turn.workspace)
            [request] = turn.requests.values()
            host.call("interaction.decide", {"turn_id": turn.id, "request_id": request["request_id"],
                                              "arguments_sha256": request["arguments_sha256"],
                                              "at": turn.tail, "approved": True})
            assert (await work).stop_reason == "end_turn"
        finally:
            client.allow.set()
    turn.load()
    assert client.buffer_reads == [str(workspace / "answer.py")]
    assert turn.approvals["1/patch_file"]["approved"] and "1/patch_file" not in turn.effects
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    assert "Save the editor buffer" in _messages(client, "agent_message_chunk")


async def test_acp_reconnect_resumes_original_pending_proposal(workspace):
    previous = EditorClient(workspace, hold=True)
    async with _connection(workspace, previous) as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        await asyncio.wait_for(previous.patch_ready.wait(), timeout=15)
        turn = _turn(workspace, session_id)
        [request] = turn.requests.values()
        assert not turn.approvals and (workspace / "answer.py").read_text() == "value = 1\n"
        process.kill()
        await process.wait()
        previous.allow.set()
        await asyncio.gather(work, return_exceptions=True)

    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        with pytest.raises(acp.RequestError):
            await _prompt(connection, session_id, "A new prompt while the old edit is pending")
        assert (await _prompt(connection, session_id, "/resume")).stop_reason == "end_turn"
    turn.load()
    assert turn.requests["1/patch_file"]["request_id"] == request["request_id"]
    assert resumed.permissions[0].tool_call_id == previous.permissions[0].tool_call_id
    starts = [update for _, update in resumed.updates if update.session_update == "tool_call"
              and update.tool_call_id == resumed.permissions[0].tool_call_id]
    assert len(starts) == 1
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


async def test_acp_cancel_commits_native_stop_before_pending_edit(workspace):
    client = EditorClient(workspace, hold=True)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.patch_ready.wait(), timeout=15)
            await connection.cancel(session_id)
            assert (await work).stop_reason == "cancelled"
        finally:
            client.allow.set()
    turn = _turn(workspace, session_id)
    assert turn.cancelled and turn.archived and not turn.closed
    assert not turn.approvals and "1/patch_file" not in turn.effects
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert not client.buffer_reads


async def test_acp_streams_live_text_before_committing_the_final_response(workspace):
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.persona]\ndefault="advice"\n[wairu.personas.advice]\ntool_allow=[]\n')
    (workspace / "companion-live").touch()
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, NEXT_PROMPT))
        try:
            await asyncio.wait_for(client.streaming.wait(), timeout=15)
            assert not work.done() and not _turn(workspace, session_id).closed
        finally:
            (workspace / "live-more").touch()
            (workspace / "live-finish").touch()
        assert (await work).stop_reason == "end_turn"
    expected = "Response in progress. Another visible fragment. Final saved answer."
    assert _turn(workspace, session_id).closed["response"] == expected
    assert _messages(client, "agent_message_chunk") == expected
