"""Exercise exact editor reads and recover a pending page through the ACP entry point."""

import asyncio
import json
import sys

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _new,
    _prompt,
    _wait_for_cut,
    acp,
)
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.editor_line_reader import EditorLineReader
from wairu.sessions.journal import SessionJournal

BUFFER = 'value = "😀editor-only"\r\n# additional evidence\r\n'

_CUT = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    if kind == 'tool.result' and wire_id == 'next-buffer-page':
        assert body['result']['result']['source'] == 'editor'
        Path('editor-read-cut').touch()
        await asyncio.Event().wait()
    await original(self, kind, step, wire_id, **body)
CodingReceipts.add_call = cut
main()
"""


async def test_editor_lines_reuses_workspace_grants_and_never_reads_disk(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    denied = tmp_path / "other.py"
    denied.write_text("ungranted\n")
    (allowed / "alias.py").symlink_to(denied)
    saved = allowed / "gone.py"
    saved.write_text("The saved copy must not be returned.\n")
    files = FilesPlugin({"allowed_dirs": [str(allowed)], "max_read_size": 64})
    await files.initialize()
    requested = []

    async def buffer(path):
        requested.append(path)
        if path == saved:
            raise ValueError("Editor declined")
        return "Line one\u2028part of line one\r\nLine two\r\n"

    reader = EditorLineReader(files, tmp_path, buffer)
    assert (await reader.read_editor_lines("allowed/alias.py"))["code"] == "outside_workspace"
    assert (await reader.read_editor_lines("../outside.py"))["code"] == "outside_workspace"
    assert not requested
    assert (await reader.read_editor_lines("allowed/gone.py"))["code"] == "buffer_unavailable"
    assert (await reader.read_editor_lines("allowed/new.py", offset=1, limit=2))["lines"] == [
        "1|Line one\u2028part of line one", "2|Line two",
    ]
    assert not (allowed / "new.py").exists()
    pinned = await reader.read_editor_lines("allowed/pinned.py")
    (allowed / "pinned.py").symlink_to("new.py")
    count = len(requested)
    assert (await reader.read_editor_lines("allowed/pinned.py", expected_revision=pinned["revision"]))["code"] == "stale_document"
    assert len(requested) == count


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("changed", [False, True], ids=["same-revision", "changed-revision"])
async def test_acp_replays_a_pinned_editor_page_after_process_loss(plan_host, changed):
    workspace, connect, model, transport, command, env = plan_host
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    first, resumed = [], []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Read unsaved evidence"
        if feedback := transport.native_feedback(messages, "next-buffer-page"):
            assert feedback[0] == ("call", "read_editor_lines")
            resumed.append(json.loads(feedback[1][1]))
            return "The buffer read settled."
        if feedback := transport.native_feedback(messages, "first-buffer-page"):
            assert feedback[0] == ("call", "read_editor_lines")
            page = json.loads(feedback[1][1])
            first.append(page)
            return "next-buffer-page", "read_editor_lines", page["next_read"]
        assert "read_editor_lines" in {row["function"]["name"] for row in body["tools"]}
        return "first-buffer-page", "read_editor_lines", {"path": "answer.py", "limit": 1, "max_chars": 12}

    class UnsavedEditor(EditorClient):
        def __init__(self, text):
            super().__init__(workspace)
            self.text = text

        async def read_text_file(self, session_id, path, **kwargs):
            assert path == str(workspace / "answer.py")
            self.buffer_reads.append(path)
            return {"content": self.text}

    model.answer = answer
    editor = UnsavedEditor(BUFFER)
    async with acp.spawn_agent_process(
        editor, sys.executable, "-c", _CUT, *command[1:], "acp", cwd=workspace, env=env, use_unstable_protocol=True,
    ) as (connection, process):
        session = await _new(connection, workspace)
        running = asyncio.create_task(_prompt(connection, session, "Page through my unsaved evidence."))
        try:
            await _wait_for_cut(running, workspace / "editor-read-cut")
            process.kill()
            await process.wait()
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
    assert editor.buffer_reads == [str(workspace / "answer.py")] * 2 and not editor.permissions
    [page] = first
    assert page["source"] == "editor" and page["lines"] == ['1|value = "😀']
    assert page["next_read"] == {"path": str(workspace / "answer.py"), "offset": 1, "limit": 1,
                                 "column_offset": 10, "expected_revision": byte_revision(BUFFER.encode()), "max_chars": 12}

    successor = UnsavedEditor(BUFFER + "# revision changed\r\n" if changed else BUFFER)
    async with connect(successor) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"
    [outcome] = resumed
    if changed:
        assert outcome["code"] == "stale_document" and "lines" not in outcome
    else:
        assert outcome["lines"] == ["1|editor-onl"] and outcome["revision"] == page["revision"]
        assert outcome["next_read"]["column_offset"] == 20
    assert successor.buffer_reads == [str(workspace / "answer.py")] and not successor.permissions
    assert (workspace / "answer.py").read_bytes() == b"value = 1\n"
    [turn] = journal.streams(str(workspace), "coding")
    events = list(journal.replay(str(workspace), "coding", turn["id"]))
    assert events[0]["body"]["editor_reader"] == 1
    [effect] = [row for row in events if row["kind"] == "effect.started" and row["body"]["call_id"] == "next-buffer-page"]
    assert effect["body"]["proof"] == {"local_read": True}
