"""Drive the real ACP entry point with the independent official client."""

import asyncio
import json
import os
import shlex
import sqlite3
import stat
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from tests import python_test_entry
from tests.integration.test_interactive_coding import (
    ACP_RESOURCE_FOLLOWUP,
    ACP_RESOURCE_PROMPT,
    BACKGROUND_ANSWER,
    BACKGROUND_RESULT,
    BACKGROUND_TEXT,
    FIRST_STEER,
    FORM_FIRST,
    FORM_LAST,
    FORM_NOTE,
    FRESH_ATTACHED,
    LOCAL_DRAFT,
    NEXT_PROMPT,
    PREMATURE_ACP_COMPLETION,
    PROMPT,
    QUESTION_PROMPT,
    QUESTION_TEXT,
    QUEUED_IMAGE,
    STRUCTURED_ACP_PROMPT,
    _eventually,
    _interactive_host,
    _question_profile,
    _seed_background_windows,
    _start,
    _stop,
    archive_host_command,
)
from tests.integration.test_interactive_coding import workspace as coding_workspace
from tests.integration.test_spec_workflows import incomplete_spec_close_fixture
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive
from wairu.sessions.editor_edit import EDITOR_APPLY_CAPABILITY, EDITOR_APPLY_METHOD
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_timeline import format_timeline, inspect_timeline

acp = pytest.importorskip("acp")
schema = acp.schema
workspace = coding_workspace

_ENTRY = python_test_entry("from tests.integration.test_acp_recorded import _run_acp\n_run_acp()")


def _run_acp():
    class ReachedBoundary:
        def set(self):
            Path(f"editor-{crash.replace('/', '-')}").touch()

    options = sys.argv[1:]
    command = ["acp", *(option for option in options if option.startswith("--"))]
    crash = next((option for option in options if not option.startswith("--")), None)
    cuts = {"background-admitted", "submission-admitted", "provider-feedback", "response-saved/0", "response-saved/1",
            "shell-before-receipt", "fork", "model"}
    reached = ReachedBoundary() if crash in cuts else Event()
    if Path("earlier-editor-catalog").exists():
        from wairu.sessions.tool_dispatch import ToolDispatcher

        ToolDispatcher.editor_patch_admission = lambda self, workspace: None
        ToolDispatcher.editor_reader_admission = lambda self, workspace: None
    _interactive_host(Path.cwd(), command, crash, reached, None, False, terminal=True)


class EditorClient:
    def __init__(self, workspace, *, dirty=False, hold=False, form_reply=None):
        self.workspace = workspace
        self.dirty = dirty
        self.hold = hold
        self.updates = []
        self.permissions = []
        self.buffer_reads = []
        self.form_reply = form_reply
        self.elicitations = []
        self.patch_ready = asyncio.Event()
        self.allow = asyncio.Event()
        self.streaming = asyncio.Event()
        self.question_ready = asyncio.Event()
        self.background_notice = asyncio.Event()
        self.submission_notice = asyncio.Event()
        self.answer = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, update))
        if update.session_update == "agent_message_chunk" and "Response in progress." in update.content.text:
            self.streaming.set()
        if update.session_update == "notice":
            if update.title == "Wairu received a companion prompt":
                self.submission_notice.set()
            else:
                self.background_notice.set()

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

    async def create_elicitation(self, message, mode, **kwargs):
        self.elicitations.append((message, mode, kwargs["wairu.dev/question"]))
        self.question_ready.set()
        if self.hold:
            await self.answer.wait()
        return self.form_reply


class EditHandoffClient(EditorClient):
    def __init__(self, workspace, *, hold_handoff=False, acknowledge="verify-saved", **kwargs):
        super().__init__(workspace, **kwargs)
        self.hold_handoff = hold_handoff
        self.acknowledge = acknowledge
        self.handoffs = []
        self.handoff_ready = asyncio.Event()
        self.verify = asyncio.Event()

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        if options[0].option_id != "verify-saved":
            return await super().request_permission(session_id, tool_call, options, **kwargs)
        assert [option.option_id for option in options] == ["verify-saved", "skip-edit"]
        assert str(self.workspace / "answer.py") == tool_call.locations[0].path
        assert "+value = 2" in tool_call.content[0].content.text
        self.handoffs.append(tool_call)
        self.handoff_ready.set()
        if self.hold_handoff:
            await self.verify.wait()
        return {"outcome": {"outcome": "selected", "optionId": self.acknowledge}}


class PatchHandoffClient(EditorClient):
    def __init__(self, workspace, *, hold_handoff=False):
        super().__init__(workspace)
        self.hold_handoff = hold_handoff
        self.buffers = {}
        self.handoffs = []
        self.handoff_ready = asyncio.Event()
        self.verify = asyncio.Event()

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        if options[0].option_id != "verify-saved":
            return await super().request_permission(session_id, tool_call, options, **kwargs)
        self.handoffs.append(tool_call)
        assert tool_call.title == "Verify the saved patch"
        self.handoff_ready.set()
        if self.hold_handoff:
            await self.verify.wait()
        return {"outcome": {"outcome": "selected", "optionId": "verify-saved"}}

    async def read_text_file(self, session_id, path, **kwargs):
        self.buffer_reads.append(path)
        assert Path(path).is_relative_to(self.workspace)
        if path in self.buffers:
            return {"content": self.buffers[path]}
        try:
            return {"content": (await asyncio.to_thread(Path(path).read_bytes)).decode()}
        except FileNotFoundError as exc:
            raise acp.RequestError.resource_not_found(path) from exc


class VersionedEditClient(PatchHandoffClient):
    def __init__(self, workspace, *, hold_apply=False, hold_reply=False, operations=None):
        super().__init__(workspace)
        self.operations = {} if operations is None else operations
        self.apply_calls = []
        self.apply_ready, self.apply_now, self.applied = asyncio.Event(), asyncio.Event(), asyncio.Event()
        if not hold_apply:
            self.apply_now.set()
        self.hold_reply = hold_reply

    async def ext_method(self, method, params):
        assert method == EDITOR_APPLY_METHOD
        ident = params["requestId"]
        self.apply_calls.append(params)
        if ident in self.operations:
            assert self.operations[ident] == params
            return {"requestId": ident, "outcome": "already_applied"}
        assert any(review.tool_call_id == params["toolCallId"] for review in self.permissions)
        self.apply_ready.set()
        await self.apply_now.wait()
        outcome = await asyncio.to_thread(self._compare_and_install, params)
        if outcome == "applied":
            self.applied.set()
            if self.hold_reply:
                await asyncio.Future()
        return {"requestId": ident, "outcome": outcome}

    def _compare_and_install(self, params):
        # Compare every buffer before installing any of the fixture's images.
        for file in params["files"]:
            path = Path(file["path"])
            assert path.is_relative_to(self.workspace) and path.resolve() == path
            disk = path.read_bytes() if path.exists() else None
            buffer = self.buffers.get(file["path"])
            before = "absent" if disk is None else byte_revision(disk)
            if before != file["before"] or (buffer is not None and byte_revision(buffer.encode()) != before):
                return "conflict"
            if disk is not None and "mode" in file and path.stat().st_mode & 0o7777 != file["mode"]:
                return "conflict"
            text = file["text"]
            assert file["after"] == ("absent" if text is None else byte_revision(text.encode()))
        for file in params["files"]:
            path, text = Path(file["path"]), file["text"]
            if text is None:
                path.unlink()
            else:
                path.write_bytes(text.encode())
                if (mode := file.get("post_mode", file.get("mode"))) is not None:
                    path.chmod(mode)
            self.buffers.pop(str(path), None)
        self.operations[params["requestId"]] = params
        return "applied"


def _connection(workspace, client, *arguments):
    return acp.spawn_agent_process(client, sys.executable, "-c", _ENTRY, *arguments, cwd=workspace,
                                   env={**os.environ, "HOME": str(workspace)}, use_unstable_protocol=True)


async def _initialize(connection, *, forms=False, notices=False, versioned=False, timeout=30):
    # Fault injection and provider fixtures can import the model runtime before serving ACP.
    init = await asyncio.wait_for(connection.initialize(
        protocol_version=1, client_capabilities=schema.ClientCapabilities(
            fs=schema.FileSystemCapabilities(read_text_file=True),
            elicitation=schema.ElicitationCapabilities(form=schema.ElicitationFormCapabilities()) if forms else None,
            session=schema.ClientSessionCapabilities(notices=schema.NoticeCapabilities()) if notices else None,
            field_meta={EDITOR_APPLY_CAPABILITY: 1} if versioned else None,
        ),
    ), timeout=timeout)
    assert init.protocol_version == 1 and init.agent_capabilities.load_session
    assert init.agent_capabilities.prompt_capabilities.image is True
    assert init.agent_capabilities.prompt_capabilities.embedded_context is True
    assert (init.agent_capabilities.field_meta or {}).get(EDITOR_APPLY_CAPABILITY) == (1 if versioned else None)


async def _new(connection, workspace, *, forms=False, notices=False, versioned=False):
    await _initialize(connection, forms=forms, notices=notices, versioned=versioned)
    result = await connection.new_session(cwd=str(workspace), mcp_servers=[])
    return result.session_id


async def _prompt(connection, session_id, text, *, timeout=30):
    return await asyncio.wait_for(
        connection.prompt(session_id, [schema.TextContentBlock(text=text)]), timeout=timeout,
    )


@pytest.mark.parametrize("engine", ["lite", "darwin"])
async def test_acp_advertises_commands_after_the_session_reply(tmp_path, engine):
    workspace = tmp_path.resolve()
    env = {**os.environ, "HOME": str(workspace), "XDG_DATA_HOME": str(workspace / "data"),
           "XDG_CONFIG_HOME": str(workspace / "config")}
    recorded = []
    advertised = asyncio.Event()

    def observe(event):
        recorded.append(event.message)
        if event.message.get("params", {}).get("update", {}).get("sessionUpdate") == "available_commands_update":
            advertised.set()

    entry = str(Path(sys.executable).with_name("wairu"))
    async with acp.spawn_agent_process(EditorClient(workspace), entry, "acp", "--engine", engine,
                                       cwd=workspace, env=env, observers=[observe]) as (connection, _):
        await _initialize(connection)
        recorded.clear()
        created = await asyncio.wait_for(connection.new_session(cwd=str(workspace), mcp_servers=[]), timeout=30)
        await asyncio.wait_for(advertised.wait(), timeout=5)
        new_wire = recorded.copy()

        recorded.clear()
        advertised.clear()
        await asyncio.wait_for(connection.load_session(cwd=str(workspace), session_id=created.session_id,
                                                       mcp_servers=[]), timeout=30)
        await asyncio.wait_for(advertised.wait(), timeout=5)

    for wire, method in ((new_wire, "session/new"), (recorded, "session/load")):
        [request] = [message for message in wire if message.get("method") == method]
        [response_index] = [index for index, message in enumerate(wire) if message.get("id") == request["id"]
                            and "result" in message]
        [(update_index, params)] = [(index, message["params"]) for index, message in enumerate(wire)
                                    if message.get("params", {}).get("update", {}).get("sessionUpdate")
                                    == "available_commands_update"]
        assert response_index < update_index
        assert params["sessionId"] == created.session_id
        names = [command["name"] for command in params["update"]["availableCommands"]]
        assert names == sorted(set(names)) and "resume" in names


@pytest.mark.parametrize("keep_open", [True, False])
async def test_acp_retains_the_journal_across_editor_sessions(tmp_path, keep_open):
    workspace = tmp_path.resolve()
    data = workspace / "data"
    journal = data / "wairu" / "journal" / "sessions.sqlite3"
    wal = journal.with_suffix(".sqlite3-wal")
    config = workspace / "profile.toml"
    await asyncio.to_thread(config.write_text, f"[wairu.protocol]\nkeep_journal_open = {str(keep_open).lower()}\n")
    env = {**os.environ, "HOME": str(workspace), "XDG_DATA_HOME": str(data)}
    entry = str(Path(sys.executable).with_name("wairu"))

    def connect():
        return acp.spawn_agent_process(EditorClient(workspace), entry, "--config", str(config), "acp",
                                       env=env, cwd=workspace)

    sessions, identities = [], []
    async with connect() as (connection, process):
        await _initialize(connection)
        assert not journal.exists()
        for _ in range(2):
            created = await asyncio.wait_for(connection.new_session(cwd=str(workspace), mcp_servers=[]), timeout=30)
            sessions.append(created.session_id)
            if keep_open:
                stat = await asyncio.to_thread(wal.stat)
                identities.append((stat.st_dev, stat.st_ino))
        assert wal.exists() == keep_open
        if keep_open:
            assert len(set(identities)) == 1
            process.kill()
            await process.wait()

    async with connect() as (connection, _):
        await _initialize(connection)
        for session_id in sessions:
            await asyncio.wait_for(connection.load_session(cwd=str(workspace), session_id=session_id,
                                                           mcp_servers=[]), timeout=30)


async def _wait_for_cut(work, path, *, timeout=20):
    async with asyncio.timeout(timeout):
        while not path.exists():
            assert not work.done(), work.exception()
            await asyncio.sleep(0.05)


@pytest.mark.parametrize("case", ["native", "literal-handoff", "literal-resend", "changed-resend"])
async def test_acp_reopens_current_source_from_settled_history(tmp_path, case):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    compacted = case != "native"
    resend = case in ("literal-resend", "changed-resend")
    source = workspace / "answer.py"
    source.write_text("value = 0\n")
    (workspace / "neighbor.txt").write_text(
        "retain the neighboring constraint\n" + "A stable reference line for an independent file.\n" * 100,
    )
    original_revision = byte_revision(source.read_bytes())
    current = "value = 1\n"
    repaired = "value = 2\n"
    initial, filler, repair = "Inspect both sources.", "Remember that the result was provisional.", "Repair the current source."
    responses = []
    quoted_source = None

    class SourcePeer(Script):
        def answer(self, body):
            messages = body["messages"]
            if replacement.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Review current source"
            request = next(row["content"] for row in reversed(messages)
                           if row["role"] == "user" and row["content"] in (initial, filler, repair))
            if request == filler:
                return "Recorded the provisional status."
            fresh = replacement.native_feedback(messages, "fresh")
            edited = replacement.native_feedback(messages, "repair")
            if request == initial:
                if not replacement.native_feedback(messages, "prior"):
                    return [("prior", "read_file_lines", {"path": source.name}),
                            ("stable", "read_file_lines", {"path": "neighbor.txt"})]
                return "Inspected both sources."
            assert request == repair
            payload = json.dumps(messages)
            assert "retain the neighboring constraint" in payload and "value = 0" not in payload
            if compacted:
                assert not replacement.native_feedback(messages, "prior")
                excerpts = (json.loads(line) for row in messages if isinstance(row["content"], str)
                            for line in row["content"].splitlines() if line.startswith('{"source":'))
                [prior] = [entry for entry in excerpts if entry.get("source") == quoted_source]
            else:
                prior = json.loads(replacement.native_feedback(messages, "prior")[-1][1])
            observed = repaired if edited else current
            assert prior["source_revision_superseded"] is True
            assert prior["read_current"] == {"path": str(source), "expected_revision": byte_revision(observed.encode())}
            responses.append(prior)
            if edited:
                assert source.read_text() == repaired
                return "Repaired the current source."
            if fresh:
                assert json.loads(fresh[-1][1])["lines"] == ["1|value = 1"]
                return "repair", "patch_file", {"path": source.name, "old_string": current.strip(),
                                                "new_string": repaired.strip()}
            return "fresh", "read_file_lines", prior["read_current"]

    script = SourcePeer()
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        with Path(flags[1]).open("a") as profile:
            profile.write(f'\n[wairu]\ndefault_provider="deepseek"\ndefault_model="{replacement.MODEL}"\n')
            profile.write("\n[wairu.compaction]\nretire_summary_sources=false\n")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        launcher = str(Path(sys.executable).with_name("wairu"))
        traces = tmp_path / "traces"
        command = [launcher, *flags[:2], "acp", "--trace-dir", str(traces), "--trace-context"]
        async with acp.spawn_agent_process(EditorClient(workspace), *command, cwd=workspace, env=env) as (conn, _):
            session = await _new(conn, workspace)
            inspected = await _prompt(conn, session, initial)
            if compacted:
                last = await _prompt(conn, session, filler)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        origin = CodingReceipts(journal, str(workspace), inspected.field_meta["wairu.dev/turnId"], parent=session)
        origin.load()
        key = origin.call_key(0, "prior")
        receipt = origin.results[key]
        assert receipt["result"]["result"]["revision"] == original_revision
        if compacted:
            turn_id = last.field_meta["wairu.dev/turnId"]
            handoff = [*flags[:2], "turn", "handoff", turn_id, "--session", session, "--keep-recent", "2"]

            def review(*args):
                code, expired, output, error = replacement.invoke(launcher, [*handoff, *args], env, workspace, 25)
                if code != 0 or expired:
                    pytest.fail((output + error).decode(), pytrace=False)
                return json.loads(output)

            proposal = await asyncio.to_thread(review)
            published = await asyncio.to_thread(review, "--commit", proposal["proposal"])
            [quoted_source] = [quote["source"] for line in published["text"].splitlines() if line.startswith("{")
                               and (quote := json.loads(line)).get("role") == "tool"
                               and "value = 0" in quote.get("text", "")]
        source.write_text(current)
        if resend:
            stop_at_pin = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if kind == 'attempt.started' and body.get('prior_live_source_retirement'):
        os._exit(74)

CodingReceipts.add = stop
main()
"""
            requests_before_cut = len(script.requests)
            cut_command = [sys.executable, "-B", "-c", stop_at_pin, *command[1:]]
            async with acp.spawn_agent_process(EditorClient(workspace), *cut_command, cwd=workspace,
                                               env=env) as (conn, process):
                await _initialize(conn)
                await conn.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                await asyncio.gather(_prompt(conn, session, repair), return_exceptions=True)
                assert await asyncio.wait_for(process.wait(), timeout=5) == 74
            stream = journal.streams(str(workspace), "coding")[0]
            cut = CodingReceipts(journal, str(workspace), stream["id"], parent=session)
            cut.load()
            pin = cut.provider_attempt["replay_pin"]
            authorize = [*flags[:2], "turn", "retry-provider", cut.id, "--at", str(cut.tail)]
            code, expired, out, err = await asyncio.to_thread(
                replacement.invoke, launcher, authorize, env, workspace, 20,
            )
            assert (code, expired) == (0, False), (out, err)
        if case == "changed-resend":
            source.write_text("value = 3\n")
            async with acp.spawn_agent_process(EditorClient(workspace), *command, cwd=workspace, env=env) as (conn, _):
                await _initialize(conn)
                await conn.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                stopped = await _prompt(conn, session, "/resume")
            cut.load()
            assert stopped.field_meta["wairu.dev/providerRecovery"]["blocked"] == "provider_retry_changed"
            assert cut.provider_attempt["replay_pin"] == pin and len(script.requests) == requests_before_cut
            assert not script.failures and not cut.closed and source.read_text() == "value = 3\n"
            return
        editor = EditorClient(workspace)
        async with acp.spawn_agent_process(editor, *command, cwd=workspace, env=env) as (conn, _):
            await _initialize(conn)
            await conn.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            try:
                final = await _prompt(conn, session, "/resume" if resend else repair)
            except acp.RequestError as exc:
                pytest.fail(repr((exc.data, script.failures)))

    assert not script.failures and len(responses) == 3, script.failures
    assert [call.title for call in editor.permissions] == ["patch_file"]
    finished = CodingReceipts(journal, str(workspace), final.field_meta["wairu.dev/turnId"], parent=session)
    finished.load()
    assert finished.closed["response"] == "Repaired the current source."
    assert source.read_text() == repaired
    origin.load()
    assert origin.results[key] == receipt
    expected = [{"turn_id": origin.id, "read_results": [origin.result_sequences[key]]}]
    attempts = [row["body"] for row in journal.replay(str(workspace), "coding", finished.id)
                if row["kind"] == "attempt.started"]
    assert len(attempts) == (4 if resend else 3)
    assert all(row["prior_live_source_retirement"] == expected for row in attempts)
    if resend:
        assert attempts[0]["replay_pin"] == attempts[1]["replay_pin"] == pin
    if compacted:
        from wairu.sessions.coding_handoff import CATEGORY
        from wairu.sessions.trace_ancestry import inspect_ancestry

        [stream] = journal.streams(str(workspace), CATEGORY)
        [record] = journal.events(str(workspace), CATEGORY, stream["id"])
        assert record["body"]["text"] == published["text"]
        trace = inspect_trace(traces / final.field_meta["wairu.dev/trace"]["file"], include_context=True)
        assert inspect_ancestry(trace, "1")["state"] == "matched_at_adapter_input"


@pytest.mark.parametrize("engine", ["lite", "darwin"])
async def test_acp_opens_a_session_without_importing_the_model_runtime(tmp_path, engine):
    launch = (
        "import sys; sys.modules['wairu.repl.session'] = None; "
        "from wairu.cli.main import main; main()"
    )
    env = {**os.environ, "HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path / "data")}
    async with acp.spawn_agent_process(
        EditorClient(tmp_path), sys.executable, "-c", launch, "acp", "--engine", engine,
        cwd=tmp_path, env=env, use_unstable_protocol=True,
    ) as (connection, _):
        await _initialize(connection, timeout=10)
        session = await connection.new_session(cwd=str(tmp_path), mcp_servers=[])
        assert session.session_id


async def test_acp_provider_status_returns_local_metadata_without_starting_a_turn(workspace):
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        result = await _prompt(connection, session_id, "/status providers openai")
    assert result.stop_reason == "end_turn"
    view = result.field_meta["wairu.dev/providers"]
    [provider] = view["providers"]
    assert view["backend"] == "untested" and view["selected_route"] is None
    assert provider["instance"] == "openai" and provider["loaded"] is None
    assert "reachability untested" in _messages(client, "agent_message_chunk")
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    assert not [row for row in journal.streams(str(workspace), "coding") if row["parent"] == session_id]


def _turn(workspace, session_id):
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    [row] = [item for item in journal.streams(str(workspace), "coding") if item["parent"] == session_id]
    turn = CodingReceipts(journal, str(workspace), row["id"], parent=session_id)
    turn.load()
    return turn


def _messages(client, kind):
    return "".join(update.content.text for _, update in client.updates if update.session_update == kind)


async def test_acp_records_image_bytes_and_recovers_the_same_turn(workspace):
    (workspace / "queued-image-vision").touch()
    image = schema.ImageContentBlock(mime_type="image/png", data=QUEUED_IMAGE, uri="https://unused.invalid/example.png")
    async with _connection(workspace, EditorClient(workspace), "response-saved/0") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(connection.prompt(session_id, [schema.TextContentBlock(text=LOCAL_DRAFT), image]))
        try:
            await _wait_for_cut(work, workspace / "editor-response-saved-0")
            turn = _turn(workspace, session_id)
            assert turn.inflight == 0 and turn.closed is None
            assert turn.opened["display_prompt"] == LOCAL_DRAFT
            assert turn.opened["options"]["require_attachments"] is True
            assert turn.opened["options"]["attachments"] == [{"data": QUEUED_IMAGE, "media_type": "image/png"}]
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == turn.id
        assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
        assert "Local draft completed." in _messages(resumed, "agent_message_chunk")
        assert _messages(resumed, "user_message_chunk") == LOCAL_DRAFT
        result = await _prompt(connection, session_id, FRESH_ATTACHED)
        assert result.stop_reason == "end_turn"
    turn.load()
    assert turn.closed["response"] == "Local draft completed." and 0 in turn.reconciled_attempts
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, FRESH_ATTACHED]


async def test_acp_rejects_invalid_attachments_and_incompatible_routes_before_admission(workspace):
    (workspace / "queued-image-vision").touch()
    (workspace / "queued-image-unavailable").touch()
    image = schema.ImageContentBlock(mime_type="image/png", data=QUEUED_IMAGE)
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        for files, error in (
            ([image.model_copy(update={"data": "not base64"})], "valid base64"),
            ([image.model_copy(update={"mime_type": "image/jpeg"})], "offered media type"),
            ([image] * 9, "at most 8"),
            ([schema.TextContentBlock(text="/plan"), image], "commands separately"),
            ([image], "known vision support"),
        ):
            with pytest.raises(acp.RequestError) as rejected:
                await asyncio.wait_for(connection.prompt(session_id, files), timeout=20)
            assert rejected.value.code == -32602 and error in rejected.value.data["message"]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    assert not journal.streams(str(workspace), "coding")
    assert not (workspace / "owner-prompts").exists() and not (workspace / "requests").exists()


@pytest.mark.parametrize("with_image", (False, True), ids=("text-context", "mixed-with-image-blob"))
async def test_acp_recovers_resource_links_and_exact_embedded_text(workspace, with_image):
    target = workspace / "linked module.py"
    target.write_text("disk contents only\n")
    snapshot = "unsaved = 'Café'\r\nvalue = 2\n"
    source = (workspace.parent / "source outside the checkout.py").as_uri()
    remote = "https://fixture.invalid/report?id=revision-1"
    caption = f"{ACP_RESOURCE_PROMPT}\nCompare it with the unsaved version."
    expected = [
        {"kind": "link", "name": "Module", "path": target.name, "fragment": "L3"},
        {"kind": "snapshot", "uri": source, "text": snapshot, "media_type": "text/x-python"},
        {"kind": "link", "name": "Report", "uri": remote},
    ]
    (workspace / "expected-editor-context.json").write_text(json.dumps(expected))
    blocks = [
        schema.TextContentBlock(text=ACP_RESOURCE_PROMPT),
        schema.ResourceContentBlock(name="Module", uri=target.as_uri() + "#L3"),
        schema.TextContentBlock(text="Compare it with the unsaved version."),
        schema.EmbeddedResourceContentBlock(resource=schema.TextResourceContents(
            uri=source, mime_type="text/x-python", text=snapshot,
        )),
        schema.ResourceContentBlock(name="Report", uri=remote),
    ]
    if with_image:
        (workspace / "queued-image-vision").touch()
        blocks.append(schema.EmbeddedResourceContentBlock(resource=schema.BlobResourceContents(
            uri="memory://editor/screenshot", blob=QUEUED_IMAGE,
        )))
    client = EditorClient(workspace)
    async with _connection(workspace, client, "response-saved/0") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(connection.prompt(session_id, blocks))
        try:
            await _wait_for_cut(work, workspace / "editor-response-saved-0")
            turn = _turn(workspace, session_id)
            assert turn.opened["display_prompt"] == caption
            assert turn.opened["prompt"].splitlines()[:5] == [
                ACP_RESOURCE_PROMPT, "[Attached resource 1]", "Compare it with the unsaved version.",
                "[Attached resource 2]", "[Attached resource 3]",
            ]
            assert json.loads(turn.opened["prompt"].rsplit("\n", 1)[1]) == expected
            assert not client.buffer_reads and "disk contents only" not in turn.opened["prompt"]
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    target.write_text("the linked file changed while Wairu was closed\n")
    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == turn.id
        assert (workspace / "owner-prompts").read_text().splitlines() == [ACP_RESOURCE_PROMPT]
        assert _messages(resumed, "user_message_chunk") == caption
        assert (await _prompt(connection, session_id, ACP_RESOURCE_FOLLOWUP)).stop_reason == "end_turn"
    turn.load()
    assert turn.closed["response"] == "Reviewed the exact editor snapshot." and 0 in turn.reconciled_attempts
    assert (workspace / "owner-prompts").read_text().splitlines() == [ACP_RESOURCE_PROMPT, ACP_RESOURCE_FOLLOWUP]


async def test_acp_checks_resource_scope_and_size_before_admission(workspace):
    outside = workspace.parent / "outside.txt"
    outside.write_text("outside fixture")
    link = workspace / "linked-outside.txt"
    link.symlink_to(outside)
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        for uri, error in (
            (outside.as_uri(), "inside this ACP workspace"),
            (link.as_uri(), "inside this ACP workspace"),
            ("file://other-host" + workspace.as_uri()[7:], "local path"),
            ("https://private@example.invalid/doc", "without embedded credentials"),
            ("https://example.invalid/%XX", "valid percent escapes"),
        ):
            with pytest.raises(acp.RequestError) as rejected:
                await asyncio.wait_for(connection.prompt(session_id, [
                    schema.ResourceContentBlock(name="Resource", uri=uri),
                ]), timeout=20)
            assert rejected.value.code == -32602 and error in rejected.value.data["message"]
        with pytest.raises(acp.RequestError) as rejected:
            await asyncio.wait_for(connection.prompt(session_id, [schema.EmbeddedResourceContentBlock(
                resource=schema.TextResourceContents(uri="memory://editor/large", text="é" * 20_000),
            )]), timeout=20)
        assert rejected.value.code == -32602 and "exceed 32 KiB" in rejected.value.data["message"]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    assert not journal.streams(str(workspace), "coding")
    assert not (workspace / "owner-prompts").exists() and not (workspace / "requests").exists()


def _background_profile(workspace):
    _question_profile(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("background_questions=true\n")
    (workspace / "background-question").touch()


def _background_address(question):
    return f"{question['turn_id']}/{question['question_id']}@{question['at']}"


_BACKGROUND_REPLY = {"answers": [{"id": "note", "answer": {"text": BACKGROUND_ANSWER}}]}


def _background_window(workspace, origin):
    [request] = origin.questions.values()
    host = HostService(origin.journal, str(workspace))
    return host, host.call("question.background.read", {"turn_id": origin.id, "question_id": request["question_id"]})


def _read_followup(workspace, origin, turn_id):
    followup = CodingReceipts(origin.journal, str(workspace), turn_id, parent=origin.parent)
    followup.load()
    return followup


async def test_acp_reopens_saved_spec_verification(workspace):
    turn = uuid4().hex
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    for seq, kind, body in (
        (1, "turn.opened", {"parent_session": "owner", "display_prompt": "Verify a specification."}),
        (2, "turn.closed", incomplete_spec_close_fixture()),
    ):
        journal.append(stream=turn, workspace=str(workspace), parent="owner", category="coding",
                       expected_tail=seq - 1, command=str(seq), kind=kind, body=body)

    replay = EditorClient(workspace)
    async with _connection(workspace, replay) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id="owner", cwd=str(workspace), mcp_servers=[])
    assert [(update.message_id, update.content.text) for _, update in replay.updates
            if update.session_update == "agent_message_chunk"] == [
        (f"{turn}/turn.closed", "The verifier finished."),
        (f"{turn}/verification", "Required shell check passed (exit 0)."),
        (f"{turn}/spec-verification/0", "Spec tasks · 1/2 checked · incomplete."),
    ]
    assert not replay.permissions and not (workspace / "requests").exists()


@pytest.mark.parametrize("verification", [None, "passed", "missing"])
async def test_acp_applies_one_approved_edit_and_replays_after_restart(workspace, verification):
    from wairu.sessions.required_check import write_workspace_check

    if verification:
        command = shlex.join([sys.executable, "verify.py"])
        if verification == "missing":
            command += " --exact"
            (workspace / "acp-show-premature-completion").touch()
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        write_workspace_check(journal, str(workspace), command)
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        with pytest.raises(acp.RequestError) as outside:
            await connection.new_session(cwd=str(workspace.parent), mcp_servers=[])
        assert outside.value.code == -32602
        # The missing-check case includes a fifth provider exchange and its journal writes.
        result = await _prompt(connection, session_id, PROMPT, timeout=60)
        assert result.stop_reason == "end_turn"
        assert "wairu.dev/trace" not in result.field_meta
    turn = _turn(workspace, session_id)
    assert turn.opened["editor_buffer_guard"] is True and turn.closed["response"] == "Verified the edit."
    check = result.field_meta.get("wairu.dev/requiredCheck")
    assert check == turn.closed.get("required_check")
    assert (check["status"] if check else None) == verification
    assert client.buffer_reads == [str(workspace / "answer.py")]

    def assistant_rows(editor):
        rows = {}
        for _, update in editor.updates:
            if update.session_update == "agent_message_chunk":
                rows[update.message_id] = rows.get(update.message_id, "") + update.content.text
        return list(rows.items())

    live_rows = assistant_rows(client)
    verification_rows = []
    if verification:
        label = "passed (exit 0)" if verification == "passed" else "missing"
        verification_rows.append((f"{turn.id}/verification", f"Required shell check {label}."))
        assert live_rows.pop() == verification_rows[0]
    *prefaces, (_, final) = live_rows
    assert final == "Verified the edit."
    assert len(prefaces) == 3 and all(text == "Preparing a tool call. " for _, text in prefaces)
    assert all(identity.startswith(f"{turn.id}/attempt/") for identity, _ in prefaces)
    starts = [update.session_update for _, update in client.updates if update.session_update in {
        "agent_message_chunk", "tool_call",
    }]
    assert starts == ["agent_message_chunk", "tool_call"] * 3 + ["agent_message_chunk"] * (1 + len(verification_rows))
    if verification == "missing":
        assert turn.check_reminder_step is not None
        assert any(step["text"] == PREMATURE_ACP_COMPLETION for step in turn.steps.values())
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
    assert assistant_rows(replay) == [*prefaces, (f"{turn.id}/turn.closed", "Verified the edit."), *verification_rows]
    order = [update.session_update for _, update in replay.updates if update.session_update in {
        "agent_message_chunk", "tool_call",
    }]
    assert order == ["agent_message_chunk", "tool_call"] * 3 + ["agent_message_chunk"] * (1 + len(verification_rows))
    requests = 5 if verification == "missing" else 4
    assert not replay.permissions and (workspace / "requests").read_text().splitlines() == ["request"] * requests


async def test_acp_reports_unavailable_trace_without_interrupting_the_turn(workspace):
    trace_dir = workspace / "traces"
    trace_dir.mkdir()
    client = EditorClient(workspace)
    async with _connection(workspace, client, "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace)
        trace_dir.rmdir()
        trace_dir.write_text("This path is no longer a directory.\n")
        result = await _prompt(connection, session_id, PROMPT)
    assert result.stop_reason == "end_turn"
    assert result.field_meta["wairu.dev/trace"] == {"state": "unavailable"}
    assert _turn(workspace, session_id).closed["response"] == "Verified the edit."
    assert _messages(client, "agent_message_chunk") == "Preparing a tool call. " * 3 + "Verified the edit."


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


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "second-buffer-dirty"])
async def test_acp_grouped_patch_compares_every_buffer_before_local_writes(workspace, dirty):
    first, second = workspace / "answer.py", workspace / "sibling.txt"
    second.write_bytes(b"old\r\n")
    patch = {"files": [{"path": target.name, "expected_revision": byte_revision(target.read_bytes()),
                        "edits": [{"old": old, "new": new}]} for target, old, new in (
                            (first, "value = 1", "value = 2"), (second, "old", "new"),
                        )], "states": ["after", "after"]}
    client = PatchHandoffClient(workspace)
    if dirty:
        client.buffers[str(second)] = "unsaved operator draft\r\n"
        patch["error"] = "Editor buffer differs from the approved file"
    (workspace / "patch-group.json").write_text(json.dumps(patch))
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        assert (await _prompt(connection, session_id, PROMPT)).stop_reason == "end_turn"
    assert client.buffer_reads == [str(first), str(second)] and not client.handoffs
    [review] = client.permissions
    assert review.title == "patch_files" and review.kind == "edit"
    assert [location.path for location in review.locations] == [str(first), str(second)]
    assert "+value = 2" in review.content[0].content.text and "+new" in review.content[0].content.text
    turn = _turn(workspace, session_id)
    assert turn.opened["editor_patch"] == "buffer" and turn.approvals["0/batch"]["approved"]
    assert bool(turn.effects) is not dirty
    assert first.read_bytes() == (b"value = 1\n" if dirty else b"value = 2\n")
    assert second.read_bytes() == (b"old\r\n" if dirty else b"new\r\n")


@pytest.mark.parametrize("conflict", (False, True), ids=("applied", "buffer-changed-after-approval"))
async def test_acp_versioned_group_applies_one_reviewed_transaction(workspace, conflict):
    first, second = workspace / "answer.py", workspace / "sibling.txt"
    moved, obsolete = workspace / "moved.txt", workspace / "obsolete.txt"
    second.write_bytes(b"first-old\r\nlast-old")
    second.chmod(0o751)
    obsolete.write_text("obsolete text\n")
    spec = {"files": [
        {"path": first.name, "expected_revision": byte_revision(first.read_bytes()),
         "edits": [{"old": "value = 1", "new": "value = 2"}]},
        {"path": second.name, "expected_revision": byte_revision(second.read_bytes()), "move_to": moved.name,
         "edits": [{"old": "first-old", "new": "changed"}, {"old": "last-old", "new": "last-new"}]},
        {"path": obsolete.name, "expected_revision": byte_revision(obsolete.read_bytes()), "delete": True},
    ], "states": ["after"] * 4, "handoff": True}
    if conflict:
        spec["error"] = "The editor reported a revision conflict"
    (workspace / "patch-group.json").write_text(json.dumps(spec))
    trace_dir = workspace / "traces"
    trace_dir.mkdir()
    client = VersionedEditClient(workspace, hold_apply=True)
    async with _connection(workspace, client, "--edit-handoff", "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace, versioned=True)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.apply_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            [params] = client.apply_calls
            assert turn.approvals["0/batch"]["approved"]
            assert params["requestId"] == turn.requests["0/batch"]["request_id"] and params["sessionId"] == session_id
            assert [file["text"] for file in params["files"]] == ["value = 2\n", "changed\r\nlast-new", None, None]
            assert first.read_bytes() == b"value = 1\n" and second.read_bytes() == b"first-old\r\nlast-old"
            assert not moved.exists() and obsolete.exists()
            if conflict:
                client.buffers[str(second)] = "new unsaved text"
        finally:
            client.apply_now.set()
        outcome = await work
    turn.load()
    assert outcome.stop_reason == "end_turn" and len(client.permissions) == 1 and not client.handoffs
    assert len(turn.effects) == len(turn.approvals) == len(turn.results) == 1
    result = turn.results["0/batch"]["result"]
    assert result["success"] is not conflict
    assert first.read_bytes() == (b"value = 1\n" if conflict else b"value = 2\n")
    assert len(client.operations) == (0 if conflict else 1)
    if conflict:
        assert not moved.exists() and obsolete.exists() and second.read_bytes() == b"first-old\r\nlast-old"
        assert client.buffers[str(second)] == "new unsaved text" and result["error_code"] == "stale_target"
    else:
        assert not second.exists() and not obsolete.exists() and moved.read_bytes() == b"changed\r\nlast-new"
        assert moved.stat().st_mode & 0o777 == 0o751
    assert turn.status()["calls"][0]["editor_handoff"]["mode"] == "versioned"
    capture = trace_dir / outcome.field_meta["wairu.dev/trace"]["file"]
    rendered = format_timeline(inspect_timeline([capture], journal=turn.journal, workspace=str(workspace)))
    assert "Versioned editor apply offered" in rendered
    assert ("Editor reported a revision conflict" if conflict else "Versioned editor apply verified") in rendered
    assert "last-new" not in capture.read_text()


async def test_acp_versioned_edit_recovers_one_install_after_lost_reply(workspace):
    (workspace / "acp-edit-handoff").touch()
    client = VersionedEditClient(workspace, hold_reply=True)
    async with _connection(workspace, client, "--edit-handoff") as (connection, process):
        session_id = await _new(connection, workspace, versioned=True)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.applied.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            assert "1/patch_file" in turn.effects and "1/patch_file" not in turn.results
            assert (workspace / "answer.py").read_bytes() == b"value = 2\n"
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    manual = PatchHandoffClient(workspace)
    async with _connection(workspace, manual) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        parked = await _prompt(connection, session_id, "resume")
        assert parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_pending"
    assert not manual.permissions and not manual.handoffs

    resumed = VersionedEditClient(workspace, operations=client.operations)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection, versioned=True)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        outcome = await _prompt(connection, session_id, "resume")
    assert outcome.field_meta["wairu.dev/turnId"] == turn.id
    assert resumed.apply_calls == client.apply_calls and len(client.operations) == 1
    assert not resumed.handoffs and len(resumed.permissions) == 1 and resumed.permissions[0].title == "run_command"
    turn.load()
    assert turn.results["1/patch_file"]["result"]["result"]["handoff"] == "editor_acknowledged"
    assert turn.closed["response"] == "Verified the edit."
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


async def test_acp_reopens_one_grouped_handoff_until_every_saved_file_matches(workspace):
    from wairu.sessions.patch_undo import PatchUndo

    source, moved, obsolete = (workspace / name for name in ("answer.py", "moved.py", "obsolete.txt"))
    source.chmod(0o751)
    obsolete.write_text("obsolete\n")
    spec = {"files": [
        {"path": source.name, "expected_revision": byte_revision(source.read_bytes()), "move_to": moved.name,
         "edits": [{"old": "value = 1", "new": "value = 2"}]},
        {"path": obsolete.name, "expected_revision": byte_revision(obsolete.read_bytes()), "delete": True},
    ], "states": ["after"] * 3, "handoff": True}
    (workspace / "patch-group.json").write_text(json.dumps(spec))
    client = PatchHandoffClient(workspace, hold_handoff=True)
    async with _connection(workspace, client, "--edit-handoff", "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace)
        assert (workspace / "traces").stat().st_mode & 0o777 == 0o700
        prompt = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
        try:
            assert source.read_bytes() == b"value = 1\n" and obsolete.exists() and not moved.exists()
            moved.write_bytes(b"value = 2\n")
            moved.chmod(0o640)
            source.unlink()
        finally:
            client.verify.set()
        parked = await prompt
    assert parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_unverified"
    turn = _turn(workspace, session_id)
    assert turn.opened["editor_patch"] == "handoff" and not turn.results
    [review] = client.permissions
    [offer] = client.handoffs
    assert offer.tool_call_id == review.tool_call_id
    assert [location.path for location in offer.locations] == [str(moved), str(source), str(obsolete)]
    assert "Move answer.py to moved.py" in review.content[0].content.text
    assert len(turn.approvals) == len(turn.effects) == 1
    assert (workspace / "requests").read_text().splitlines() == ["request"]
    with pytest.raises(sqlite3.IntegrityError, match="Recorded editor patches require a compatible owner"):
        turn.journal.append(stream=turn.id, workspace=turn.workspace, parent=turn.parent, category=turn.category,
                            expected_tail=turn.tail, command="earlier-editor-result", kind="tool.result",
                            body={"editor_edit_handoff": 1, "call_id": "batch"})

    obsolete.unlink()
    resumed = PatchHandoffClient(workspace)
    async with _connection(workspace, resumed, "--trace-dir=traces") as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        unsafe_mode = await _prompt(connection, session_id, "resume")
        assert unsafe_mode.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_unverified"
        assert moved.stat().st_mode & 0o777 == 0o640
        moved.chmod(0o751)
        settled = await _prompt(connection, session_id, "resume")
        assert settled.field_meta["wairu.dev/turnId"] == turn.id
    turn.load()
    assert len(turn.approvals) == len(turn.effects) == len(turn.results) == 1
    assert all(update.field_meta == offer.field_meta and update.tool_call_id == offer.tool_call_id for update in resumed.handoffs)
    assert not resumed.permissions and len(resumed.handoffs) == 2
    assert turn.results["0/batch"]["result"]["result"]["handoff"] == "editor_acknowledged"
    assert PatchUndo(turn.journal, workspace).latest() is None
    trace_dir = workspace / "traces"
    captures = [trace_dir / reply.field_meta["wairu.dev/trace"]["file"] for reply in (parked, unsafe_mode, settled)]
    timeline = inspect_timeline(captures, journal=turn.journal, workspace=str(workspace))
    assert all(not capture["unavailable_links"] for capture in timeline["captures"])
    assert "Editor acknowledged the saved patch" in format_timeline(timeline)
    assert all(str(workspace) not in capture.read_text() and "obsolete.txt" not in capture.read_text() for capture in captures)


async def test_acp_handoff_requires_the_saved_revision_even_when_a_companion_approves(workspace):
    (workspace / "acp-edit-handoff").touch()
    earlier_catalog = workspace / "earlier-editor-catalog"
    earlier_catalog.touch()
    trace_dir = workspace / "traces"
    trace_dir.mkdir()
    client = EditHandoffClient(workspace, hold=True, hold_handoff=True)
    target = workspace / "answer.py"
    async with _connection(workspace, client, "--edit-handoff", "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.patch_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            [request] = turn.requests.values()
            HostService(turn.journal, turn.workspace).call("interaction.decide", {
                "turn_id": turn.id, "request_id": request["request_id"], "arguments_sha256": request["arguments_sha256"],
                "at": turn.tail, "approved": True,
            })
            await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
            assert target.read_text() == "value = 1\n"
            client.dirty = True
            client.verify.set()
            parked = await work
        finally:
            client.allow.set()
            client.verify.set()
        assert parked.stop_reason == "end_turn" and parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_unverified"
        assert target.read_text() == "value = 1\n" and client.dirty
        assert "Send `resume`" in _messages(client, "agent_message_chunk")
    turn.load()
    assert turn.opened["editor_edit_handoff"] == 1
    assert "editor_patch" not in turn.opened
    assert "editor_reader" not in turn.opened
    assert not turn.closed and "1/patch_file" not in turn.results
    assert turn.effects["1/patch_file"]["proof"]["editor_handoff"]["request_id"] == request["request_id"]
    assert turn.status()["calls"][1]["editor_handoff"] == {
        "request_id": request["request_id"], "state": "awaiting_acknowledgment",
    }
    assert client.handoffs[0].tool_call_id == client.permissions[0].tool_call_id
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]

    earlier_catalog.unlink()
    target.write_text("value = 2\n")
    resumed = EditHandoffClient(workspace)
    async with _connection(workspace, resumed, "--trace-dir=traces", "--trace-context") as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == turn.id
    turn.load()
    assert resumed.handoffs[0].field_meta == client.handoffs[0].field_meta
    assert turn.results["1/patch_file"]["result"]["result"]["handoff"] == "editor_acknowledged"
    assert turn.closed["response"] == "Verified the edit."
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "run_command"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    paths = []
    for reply in (parked, result):
        trace = reply.field_meta["wairu.dev/trace"]
        assert set(trace) == {"file"} and Path(trace["file"]).name == trace["file"]
        path = trace_dir / trace["file"]
        assert path.name.startswith(turn.id + "-") and stat.S_IMODE(path.stat().st_mode) == 0o600
        paths.append(path)
    assert paths[0] != paths[1]
    first_trace, resumed_trace = map(inspect_trace, paths)
    assert first_trace["closed"] and first_trace["exit_code"] == 1 and first_trace["counts"]["turn.suspended"] == 1
    assert resumed_trace["closed"] and resumed_trace["exit_code"] == 0 and resumed_trace["context_comparison"]
    timeline = inspect_timeline(paths, journal=turn.journal, workspace=str(workspace))
    assert all(not capture["unavailable_links"] for capture in timeline["captures"])
    offered = next(row for row in timeline["events"] if row["sequence"] == turn.effect_sequences["1/patch_file"])
    acknowledged = next(row for row in timeline["events"] if row["sequence"] == turn.result_sequences["1/patch_file"])
    assert [mark["capture"] for mark in offered["observed_in"]] == [1]
    assert [mark["capture"] for mark in acknowledged["observed_in"]] == [2]
    assert acknowledged["effect_start_sequence"] == offered["sequence"]
    rendered = format_timeline(timeline)
    assert "Editor handoff offered" in rendered and "Editor acknowledged the saved revision" in rendered
    public = trace_dir / "shareable.json"
    export_shareable_trace(paths[1], public)
    for content in (paths[0].read_text(), rendered, public.read_text()):
        assert PROMPT not in content and str(target) not in content and "value = 2" not in content


async def test_acp_handoff_does_not_adopt_saved_bytes_without_positive_acknowledgment(workspace):
    (workspace / "acp-edit-handoff").touch()
    client = EditHandoffClient(workspace, hold_handoff=True)
    async with _connection(workspace, client, "--edit-handoff") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            (workspace / "answer.py").write_text("value = 2\n")
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    turn.load()
    with pytest.raises(sqlite3.IntegrityError, match="Recorded editor handoff requires a compatible owner"):
        turn.journal.append(stream=turn.id, workspace=turn.workspace, parent=turn.parent, category="coding",
                            expected_tail=turn.tail, command="old-writer", kind="tool.result", body={})
    assert "1/patch_file" not in turn.results and not turn.closed

    # An exact on-disk post-image alone cannot settle this recorded effect.
    resumed = EditHandoffClient(workspace, hold_handoff=True, acknowledge="skip-edit")
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        work = asyncio.create_task(_prompt(connection, session_id, "resume"))
        try:
            await asyncio.wait_for(resumed.handoff_ready.wait(), timeout=15)
            assert not work.done() and not resumed.buffer_reads
            assert resumed.handoffs[0].tool_call_id == client.handoffs[0].tool_call_id
            assert resumed.handoffs[0].field_meta == client.handoffs[0].field_meta
        finally:
            resumed.verify.set()
        assert (await work).field_meta["wairu.dev/turnId"] == turn.id
    turn.load()
    assert turn.results["1/patch_file"]["result"]["success"] is False
    assert turn.closed["response"] == "The editor skipped the edit handoff."
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
async def test_acp_handoff_confirms_the_other_native_file_tools(workspace, tool):
    (workspace / "acp-edit-handoff").write_text(tool)
    client = EditHandoffClient(workspace, hold_handoff=True)
    target = workspace / "answer.py"
    async with _connection(workspace, client, "--edit-handoff") as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
            assert target.read_text() == "value = 1\n"
            target.write_text("value = 2\n")
        finally:
            client.verify.set()
        assert (await work).stop_reason == "end_turn"
    turn = _turn(workspace, session_id)
    payload = turn.results[f"1/{tool}"]["result"]["result"]
    assert payload["handoff"] == "editor_acknowledged"
    assert payload["revision"] == turn.requests[f"1/{tool}"]["file"]["after"]
    if tool == "edit_file":
        assert payload["failed"] == 0
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "run_command"]


async def test_acp_cancel_stops_the_turn_during_the_editor_handoff(workspace):
    (workspace / "acp-edit-handoff").touch()
    client = EditHandoffClient(workspace, hold_handoff=True)
    async with _connection(workspace, client, "--edit-handoff") as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.handoff_ready.wait(), timeout=15)
            await connection.cancel(session_id)
            assert (await work).stop_reason == "cancelled"
        finally:
            client.verify.set()
    turn = _turn(workspace, session_id)
    assert turn.cancelled and turn.archived and "1/patch_file" not in turn.results
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]


@pytest.mark.parametrize("cut", ["before-consent", "after-consent"])
async def test_acp_reconnect_resumes_original_pending_proposal(workspace, cut):
    class HeldBufferRead(EditorClient):
        def __init__(self, workspace):
            super().__init__(workspace)
            self.read_pending = asyncio.Event()

        async def read_text_file(self, *args, **kwargs):
            self.read_pending.set()
            await self.allow.wait()
            return await super().read_text_file(*args, **kwargs)

    committed = cut == "after-consent"
    previous = HeldBufferRead(workspace) if committed else EditorClient(workspace, hold=True)
    async with _connection(workspace, previous) as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            boundary = previous.read_pending if committed else previous.patch_ready
            await asyncio.wait_for(boundary.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            [request] = turn.requests.values()
            approval = turn.approvals.get("1/patch_file")
            sequence = turn.approval_sequences.get("1/patch_file")
            assert bool(approval) is committed and "1/patch_file" not in turn.effects
            assert (workspace / "answer.py").read_text() == "value = 1\n"
            if committed:
                assert approval["approved"] is True
                process.stdin.close()
                assert await asyncio.wait_for(process.wait(), timeout=8) == 0
            else:
                process.kill()
                await process.wait()
        finally:
            previous.allow.set()
            work.cancel()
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
    patch_id = previous.permissions[0].tool_call_id
    if committed:
        assert all(tool.tool_call_id != patch_id for tool in resumed.permissions)
        assert turn.approvals["1/patch_file"] == approval and turn.approval_sequences["1/patch_file"] == sequence
        assert resumed.buffer_reads == [str(workspace / "answer.py")]
    else:
        assert resumed.permissions[0].tool_call_id == patch_id
    starts = [update for _, update in resumed.updates if update.session_update == "tool_call"
              and update.tool_call_id == patch_id]
    assert len(starts) == 1
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


@pytest.mark.parametrize("failure", ["request-error", "unknown-option", "companion"])
async def test_acp_unanswered_permission_reopens_without_a_new_proposal(workspace, failure):
    class UnavailableReview(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            await super().request_permission(session_id, tool_call, options, **kwargs)
            if failure != "unknown-option":
                raise acp.RequestError.method_not_found("session/request_permission")
            return {"outcome": {"outcome": "selected", "optionId": "allow-always"}}

    previous = UnavailableReview(workspace)
    async with _connection(workspace, previous) as (connection, _):
        session_id = await _new(connection, workspace)
        parked = await _prompt(connection, session_id, PROMPT)
    state = "awaiting_editor_approval"
    assert parked.stop_reason == "end_turn" and parked.field_meta["wairu.dev/editorApproval"] == state
    assert "Send `resume`" in _messages(previous, "agent_message_chunk")
    turn = _turn(workspace, session_id)
    [offer] = turn.requests.values()
    assert turn.blocked["state"] == state and not turn.approvals and not turn.closed
    assert "1/patch_file" not in turn.effects and "1/patch_file" not in turn.results
    assert not previous.buffer_reads and (workspace / "answer.py").read_text() == "value = 1\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2

    decided = None
    if failure == "companion":
        decided = HostService(turn.journal, turn.workspace).call("interaction.decide", {
            "turn_id": turn.id, "request_id": offer["request_id"], "arguments_sha256": offer["arguments_sha256"],
            "at": turn.tail, "approved": True,
        })
    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert (loaded.field_meta or {}).get("wairu.dev/editorApproval") == (None if decided else state)
        assert (await _prompt(connection, session_id, f"resume {turn.id}")).stop_reason == "end_turn"
    turn.load()
    assert turn.requests["1/patch_file"] == offer and turn.approvals["1/patch_file"]["approved"] is True
    identifier = previous.permissions[0].tool_call_id
    if decided:
        assert turn.approval_sequences["1/patch_file"] == decided["sequence"]
        assert all(tool.tool_call_id != identifier for tool in resumed.permissions)
    else:
        assert resumed.permissions[0].tool_call_id == identifier
        assert resumed.permissions[0].content == previous.permissions[0].content
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


async def test_acp_unanswered_handoff_keeps_the_original_acknowledgment_open(workspace):
    class UnavailableHandoff(EditHandoffClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            reply = await super().request_permission(session_id, tool_call, options, **kwargs)
            if options[0].option_id == "verify-saved":
                raise acp.RequestError.request_cancelled()
            return reply

    target = workspace / "answer.py"
    (workspace / "acp-edit-handoff").touch()
    previous = UnavailableHandoff(workspace, hold_handoff=True)
    async with _connection(workspace, previous, "--edit-handoff") as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(previous.handoff_ready.wait(), timeout=15)
            target.write_text("value = 2\n")
        finally:
            previous.verify.set()
        parked = await work
    assert parked.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_pending"
    turn = _turn(workspace, session_id)
    key = "1/patch_file"
    sequence = turn.effect_sequences[key]
    assert turn.approvals[key]["approved"] and key not in turn.results and not turn.closed
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2

    resumed = EditHandoffClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session_id, "resume")).stop_reason == "end_turn"
    turn.load()
    assert turn.effect_sequences[key] == sequence and turn.closed["response"] == "Verified the edit."
    assert not [tool for tool in resumed.permissions if tool.title == "patch_file"]
    [confirmed] = resumed.handoffs
    [original] = previous.handoffs
    assert confirmed.tool_call_id == original.tool_call_id and confirmed.field_meta == original.field_meta
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


async def test_acp_reviews_and_authorizes_one_pinned_resend_after_the_edit(workspace):
    command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "host"]
    env = {**os.environ, "HOME": str(workspace)}
    async with connect_host(workspace, command=command, env=env) as companion:
        async with _connection(workspace, EditorClient(workspace), "provider-feedback") as (connection, process):
            session_id = await _new(connection, workspace)
            work = asyncio.create_task(_prompt(connection, session_id, PROMPT, timeout=60))
            try:
                await _wait_for_cut(work, workspace / "editor-provider-feedback", timeout=45)
                turn = _turn(workspace, session_id)
                assert turn.inflight == 2 and turn.provider_retry_eligible
                before = await companion.provider_recovery(turn.id)
                assert before["recovery"] == {"state": "unsettled", "step": 2,
                                               "attempt_sequence": turn.provider_attempt["sequence"], "retry_eligible": True,
                                               "read_timeout_eligible": True}
                with pytest.raises(HostError) as busy:
                    await companion.authorize_provider_retry(turn.id, at=before["through_seq"])
                assert busy.value.error["code"] == "busy"
                process.kill()
                await process.wait()
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        resumed = EditorClient(workspace)
        async with _connection(workspace, resumed) as (connection, _):
            foreign = await _new(connection, workspace)
            loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
            assert before["coordinator_active"]
            reopened = loaded.field_meta["wairu.dev/providerRecovery"]
            assert not reopened["coordinator_active"]
            assert reopened == await companion.provider_recovery(turn.id)
            # The live adapter can publish transport evidence before the cut
            # without advancing the native attempt or authorization cursor.
            assert {key: reopened[key] for key in ("turn_id", "through_seq", "recovery")} == {
                key: before[key] for key in ("turn_id", "through_seq", "recovery")
            }
            assert "check for a saved reply" in _messages(resumed, "agent_message_chunk")
            result = await _prompt(connection, session_id, "resume")
            snapshot = result.field_meta["wairu.dev/providerRecovery"]
            assert result.stop_reason == "end_turn" and snapshot["blocked"] == "provider_outcome_unknown"
            assert "Wairu could not verify a completed reply for model step 3" in _messages(resumed, "agent_message_chunk")
            assert snapshot["through_seq"] > before["through_seq"]
            at = snapshot["through_seq"]
            decision = f"retry-provider {turn.id} {at}"
            status = await _prompt(connection, session_id, "recovery")
            assert status.field_meta["wairu.dev/providerRecovery"] == await companion.provider_recovery(turn.id)
            for target, invalid in ((foreign, decision), (session_id, f"retry-provider {turn.id} {before['through_seq']}")):
                with pytest.raises(acp.RequestError) as refused:
                    await _prompt(connection, target, invalid)
                assert refused.value.code == -32602
            async with connect_host(workspace, command=command, env=env, read_only=True) as viewer:
                assert await viewer.provider_recovery(turn.id) == status.field_meta["wairu.dev/providerRecovery"]
                with pytest.raises(HostError) as denied:
                    await viewer.authorize_provider_retry(turn.id, at=at, http_read_timeout=8)
                assert denied.value.error["code"] == "forbidden"
            authorized = await _prompt(connection, session_id, decision)
            receipt = authorized.field_meta["wairu.dev/providerRetry"]
            assert receipt == await companion.authorize_provider_retry(turn.id, at=at)
            assert receipt["attempt_sequence"] == before["recovery"]["attempt_sequence"] and "replay_pin" not in receipt
            assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
            assert (workspace / "answer.py").read_text() == "value = 2\n"
            assert not (workspace / "checks").exists()
            assert not resumed.permissions

        recovered = EditorClient(workspace)
        async with _connection(workspace, recovered) as (connection, _):
            await _initialize(connection)
            loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
            assert loaded.field_meta["wairu.dev/providerRecovery"]["recovery"]["state"] == "authorized"
            assert (await _prompt(connection, session_id, decision)).field_meta["wairu.dev/providerRetry"] == receipt
            outcome = await _prompt(connection, session_id, "resume", timeout=60)
            assert outcome.field_meta["wairu.dev/turnId"] == turn.id
            assert (await _prompt(connection, session_id, decision)).field_meta["wairu.dev/providerRetry"] == receipt
        assert (await companion.provider_recovery(turn.id))["recovery"] is None
    turn.load()
    assert len(turn.provider_retries) == 1 and turn.closed["response"] == "Verified the edit."
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


@pytest.mark.parametrize("amend", [False, True], ids=["new-authorization", "amend-authorization"])
async def test_installed_acp_resends_one_recorded_request_with_a_longer_timeout(tmp_path, amend):
    from time import sleep

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")

    class SlowFeedback(Script):
        def answer(self, body):
            feedback = [row for row in body["messages"] if row["role"] == "tool"]
            if not feedback:
                return "file-read", "read_file_lines", {"path": "fixture.py", "offset": 1, "limit": 1}
            assert len(feedback) == 1 and "value = 42" in feedback[0]["content"]

            def respond():
                sleep(1.6)
                return "The saved read confirms the answer."

            return respond

    with replacement.serve(script := SlowFeedback()) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        workspace = Path(env["HOME"])
        (workspace / "fixture.py").write_text("value = 42\n")
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            profile.read_text().replace("deepseek", "vllm").replace(replacement.MODEL.replace("deepseek", "vllm"), "qwen4")
            .replace('thinking="disabled"', 'timeout=1\ntransport="httpx"\nfallback_context_length=32768')
            + '\nstream_tools=true\n[wairu]\ndefault_provider="vllm"\ndefault_model="qwen4"\n',
        )
        original = profile.read_bytes()
        launch = [str(entry), "--config", str(profile), "acp"]

        def connect(client):
            return acp.spawn_agent_process(client, *launch, cwd=workspace, env=env)

        editor = EditorClient(workspace)
        async with connect(editor) as (connection, _):
            session = await _new(connection, workspace)
            result = await _prompt(connection, session, "Read fixture.py and confirm the answer.")
            recovery = result.field_meta["wairu.dev/providerRecovery"]
            original_attempt = recovery["recovery"]["attempt_sequence"]
            assert recovery["provider_outcome"]["failure"] == {"kind": "transport_timeout", "timeout_scope": "read"}
            assert "Provider read timed out" in _messages(editor, "agent_message_chunk")
            turn = _turn(workspace, session)
            assert len(turn.results) == 1 and len(script.requests) == 2
            if amend:
                await _prompt(connection, session, f"retry-provider {turn.id} {turn.tail}")
                turn.load()
            cursor = turn.tail
            action = f"retry-provider {turn.id} {cursor} --retry-read-timeout"
            with pytest.raises(acp.RequestError):
                await _prompt(connection, session, action + " 0")
            foreign = await connection.new_session(cwd=str(workspace), mcp_servers=[])
            with pytest.raises(acp.RequestError):
                await _prompt(connection, foreign.session_id, action + " 8")
            try:
                result = await _prompt(connection, session, action + " 8")
            except acp.RequestError as exc:
                pytest.fail(f"Timeout authorization was refused: {exc.data}")
            receipt = result.field_meta["wairu.dev/providerRetry"]
            assert receipt["attempt_sequence"] == original_attempt and receipt["http_read_timeout"] == 8
            assert len(script.requests) == 2 and profile.read_bytes() == original
            assert "8s" in _messages(editor, "agent_message_chunk")
            turn.load()
            assert len(turn.provider_retries) == 1 and turn.pending_provider_retry["http_read_timeout"] == 8

        async with connect(EditorClient(workspace)) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            repeated = await _prompt(connection, session, action + " 8")
            assert repeated.field_meta["wairu.dev/providerRetry"] == receipt
            with pytest.raises(acp.RequestError):
                await _prompt(connection, session, action + " 9")
            assert len(script.requests) == 2
            resumed = await _prompt(connection, session, "resume")
            assert "wairu.dev/providerRecovery" not in resumed.field_meta
            repeated = await _prompt(connection, session, action + " 8")
            assert repeated.field_meta["wairu.dev/providerRetry"] == receipt

        if amend:
            host = [str(entry), "--config", str(profile), "host"]
            async with connect_host(workspace, command=host, env=env) as companion:
                assert await companion.authorize_provider_retry(turn.id, at=cursor, http_read_timeout=8) == receipt

    turn.load()
    assert turn.closed["response"] == "The saved read confirms the answer."
    assert len(turn.results) == 1 and profile.read_bytes() == original
    assert len(script.requests) == 3 and script.requests[1] == script.requests[2] and not script.failures


@pytest.mark.parametrize("preauthorize", [False, True], ids=["ordinary-resume", "authorized-before-lookup"])
async def test_acp_reuses_a_saved_reply_before_resending(preauthorize, workspace):
    async with _connection(workspace, EditorClient(workspace), "response-saved/1") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await _wait_for_cut(work, workspace / "editor-response-saved-1")
            turn = _turn(workspace, session_id)
            assert turn.inflight == 1 and not turn.requests
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    resumed = EditorClient(workspace, hold=True)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert loaded.field_meta["wairu.dev/providerRecovery"]["recovery"]["state"] == "unsettled"
        if preauthorize:
            result = await _prompt(connection, session_id, f"retry-provider {turn.id} {turn.tail}")
            assert result.field_meta["wairu.dev/providerRetry"]["step"] == 1
        work = asyncio.create_task(_prompt(connection, session_id, "resume"))
        try:
            await asyncio.wait_for(resumed.patch_ready.wait(), timeout=15)
            turn.load()
            assert turn.reconciled_attempts[1]["attempt_sequence"] == turn.provider_attempt["sequence"]
            attempt_id = f"{turn.id}/attempt/{turn.provider_attempt['sequence']}"
            [preface_at] = [index for index, (_, update) in enumerate(resumed.updates)
                            if update.session_update == "agent_message_chunk" and update.message_id == attempt_id
                            and update.content.text == "Preparing a tool call. "]
            [tool_at] = [index for index, (_, update) in enumerate(resumed.updates)
                         if update.session_update == "tool_call" and update.title == "patch_file"]
            assert preface_at < tool_at
            assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
            assert (workspace / "answer.py").read_text() == "value = 1\n"
        finally:
            resumed.allow.set()
        assert (await work).field_meta["wairu.dev/turnId"] == turn.id
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


async def test_acp_archives_an_uncertain_shell_effect_and_recovers_the_reserved_fork(workspace):
    from llmcore.models import ChatSession

    async with _connection(workspace, EditorClient(workspace), "shell-before-receipt") as (connection, process):
        session_id = await _new(connection, workspace)
        initial = await _prompt(connection, session_id, LOCAL_DRAFT)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await _wait_for_cut(work, workspace / "editor-shell-before-receipt")
            journal = SessionJournal(workspace / ".local/share/wairu/journal")
            turn_id = pending_interactive(journal, str(workspace), session_id)
            assert turn_id and turn_id != initial.field_meta["wairu.dev/turnId"]
            turn = CodingReceipts(journal, str(workspace), turn_id, parent=session_id)
            turn.load()
            assert turn.opened["history"]["count"] > 0 and "2/run_command" not in turn.results
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    first_cursor = turn.tail
    effect = {"step": 2, "sequence": turn.effect_sequences["2/run_command"], "tool": "run_command"}
    source = workspace / "sessions" / (turn.opened["llmcore_session_id"] + ".json")
    source_before = source.read_bytes()
    requests = (workspace / "requests").read_bytes()
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"

    archiver = EditorClient(workspace)
    async with _connection(workspace, archiver, "fork") as (connection, process):
        foreign = await _new(connection, workspace)
        loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        opened = loaded.field_meta["wairu.dev/turnArchive"]
        assert opened["unconfirmed"] == {"model_step": None, "session_hook": False, "effect_count": 1, "effects": [effect]}
        outcome = await _prompt(connection, session_id, "resume")
        review = outcome.field_meta["wairu.dev/turnArchive"]
        at = review["reviewed_at"]
        assert at > first_cursor and review["unconfirmed"] == opened["unconfirmed"]
        assert "Unconfirmed run_command" in _messages(archiver, "agent_message_chunk")
        assert "verify.py" not in json.dumps(review)
        decision = f"archive {turn_id} {at}"
        for target, invalid in ((foreign, decision), (session_id, f"archive {turn_id} {first_cursor}")):
            with pytest.raises(acp.RequestError) as rejected:
                await _prompt(connection, target, invalid)
            assert rejected.value.code == -32602
        work = asyncio.create_task(_prompt(connection, session_id, decision))
        try:
            await _wait_for_cut(work, workspace / "editor-fork")
            turn.load()
            assert turn.archive_request and turn.archived is None
            reserved_path = workspace / "sessions" / (turn.archive_request["destination_session"] + ".json")
            assert reserved_path.exists()
            assert (workspace / "requests").read_bytes() == requests
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    recovered = EditorClient(workspace)
    async with _connection(workspace, recovered) as (connection, _):
        await _initialize(connection)
        loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        reserved = loaded.field_meta["wairu.dev/turnArchive"]
        assert reserved["state"] == "reserved" and reserved["reviewed_at"] == at < reserved["through_seq"]
        assert (await _prompt(connection, session_id, "archive-review")).field_meta["wairu.dev/turnArchive"] == reserved
        env = {**os.environ, "HOME": str(workspace)}
        async with connect_host(workspace, command=archive_host_command(read_only=True), env=env, read_only=True) as viewer:
            assert await viewer.inspect_archive(initial.field_meta["wairu.dev/turnId"], conversation=True) == reserved
            with pytest.raises(HostError) as denied:
                await viewer.archive_turn(turn_id, at=at)
            assert denied.value.error["code"] == "forbidden"
        async with connect_host(workspace, command=archive_host_command(), env=env) as companion:
            finished = await companion.archive_turn(turn_id, at=at)
            assert await companion.inspect_archive(turn_id) == finished
        assert finished["state"] == "archived" and finished["unconfirmed"] == review["unconfirmed"]
        assert (await _prompt(connection, session_id, decision)).field_meta["wairu.dev/turnArchive"] == finished
        assert (workspace / "requests").read_bytes() == requests
        successor = await _prompt(connection, session_id, FRESH_ATTACHED)
        assert successor.field_meta["wairu.dev/turnId"] not in {turn_id, initial.field_meta["wairu.dev/turnId"]}
    turn.load()
    assert turn.archived["destination_session"] == reserved_path.stem and not turn.closed
    assert source.read_bytes() == source_before
    messages = ChatSession.model_validate_json(reserved_path.read_text()).messages
    assert [m.content for m in messages if m.role != "system"] == [
        LOCAL_DRAFT, "Local draft completed.", FRESH_ATTACHED, "Fresh attached prompt completed.",
    ]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


async def test_acp_archive_preserves_a_queued_stop_and_rejects_the_wrong_pinned_store(workspace):
    async with _connection(workspace, EditorClient(workspace), "model") as (connection, process):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, NEXT_PROMPT))
        try:
            await _wait_for_cut(work, workspace / "editor-model")
            turn = _turn(workspace, session_id)
            assert turn.opened["history"]["count"] == 0 and turn.initial_input["store"]
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    profile_path = workspace / "fixture.toml"
    original = profile_path.read_text()
    old_store, other_store = (json.dumps(str(workspace / name)) for name in ("sessions", "other-sessions"))
    profile_path.write_text(original.replace(f"path={old_store}", f"path={other_store}"))
    decision = f"archive {turn.id} {turn.tail}"
    try:
        async with _connection(workspace, EditorClient(workspace)) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
            with pytest.raises(acp.RequestError) as refused:
                await _prompt(connection, session_id, decision)
            assert refused.value.code == -32602 and "original Wairu profile" in refused.value.data["message"]
        turn.load()
        assert turn.inflight == 0 and not turn.archive_request
    finally:
        profile_path.write_text(original)

    command = uuid4().hex
    host = HostService(turn.journal, turn.workspace)
    host.call("turn.cancel", {"turn_id": turn.id, "at": turn.tail, "command_id": command})
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        with pytest.raises(acp.RequestError) as stop_won:
            await _prompt(connection, session_id, decision)
        assert "A stop is queued" in stop_won.value.data["message"]
        assert (await _prompt(connection, session_id, "resume")).stop_reason == "cancelled"
    turn.load()
    assert turn.archived and turn.cancelled["command_id"] == command
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]


async def test_acp_cancel_commits_native_stop_before_pending_edit(workspace):
    trace_dir = workspace / "traces"
    trace_dir.mkdir()
    client = EditorClient(workspace, hold=True)
    async with _connection(workspace, client, "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, PROMPT))
        try:
            await asyncio.wait_for(client.patch_ready.wait(), timeout=15)
            await connection.cancel(session_id)
            result = await work
            assert result.stop_reason == "cancelled"
        finally:
            client.allow.set()
    turn = _turn(workspace, session_id)
    assert turn.cancelled and turn.archived and not turn.closed
    assert not turn.approvals and "1/patch_file" not in turn.effects
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert not client.buffer_reads
    path = trace_dir / result.field_meta["wairu.dev/trace"]["file"]
    report = inspect_timeline([path], journal=turn.journal, workspace=str(workspace))
    assert report["captures"][0]["closed"] and report["captures"][0]["exit_code"] == 130
    assert [row["kind"] for row in report["events"]][-2:] == ["turn.cancelled", "turn.archived"]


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


async def test_acp_delivers_mcp_progress_on_the_running_call(tmp_path):
    from inspect import signature

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    ClientSession = pytest.importorskip("mcp.client.session").ClientSession
    if "progress_callback" not in signature(ClientSession.call_tool).parameters:
        pytest.skip("Requires the MCP SDK progress callback")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    server = Path(__file__).parents[1] / "fixtures" / "mcp_catalog_server.py"
    calls = tmp_path / "progress.jsonl"

    class ProgressScript(Script):
        def answer(self, body):
            if any(message["role"] == "tool" for message in body["messages"]):
                return "The remote tool completed."
            return "progress-call", "dynamic__progress", {}

    class ProgressClient(EditorClient):
        def __init__(self):
            super().__init__(tmp_path)
            self.progress = asyncio.Event()

        async def session_update(self, session_id, update, **kwargs):
            await super().session_update(session_id, update, **kwargs)
            if "wairu.dev/mcpProgress" in (getattr(update, "field_meta", None) or {}):
                self.progress.set()

    client = ProgressClient()
    with replacement.serve(ProgressScript()) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        config = tmp_path / "wairu.toml"
        with config.open("a") as profile:
            profile.write(
                '\n[wairu.mcp.servers.dynamic]\n'
                f'command={json.dumps(sys.executable)}\n'
                f'args={json.dumps([str(server), str(calls), "progress"])}\n'
                'allow=["progress"]\n'
            )
        launch = [str(entry), "--config", str(config), "acp"]
        async with acp.spawn_agent_process(client, *launch, cwd=tmp_path, env=env) as (connection, _):
            session_id = await _new(connection, tmp_path)
            work = asyncio.create_task(_prompt(connection, session_id, "Track the remote tool."))
            try:
                await asyncio.wait_for(client.progress.wait(), timeout=15)
                assert not work.done()
                updates = [update for scope, update in client.updates if scope == session_id]
                [start] = [update for update in updates if update.session_update == "tool_call"]
                [progress] = [update for update in updates if (getattr(update, "field_meta", None) or {}).get(
                    "wairu.dev/mcpProgress")]
                assert start.title == "dynamic__progress" and progress.tool_call_id == start.tool_call_id
                assert progress.status == "in_progress"
                assert progress.title == "dynamic__progress · MCP progress 2/5"
                assert progress.field_meta == {"wairu.dev/mcpProgress": {"progress": 2.0, "total": 5.0}}
            finally:
                calls.with_suffix(".release").touch()
                result = await work
            assert result.stop_reason == "end_turn"
            assert _messages(client, "agent_message_chunk") == "The remote tool completed."
        [settled] = [update for _, update in client.updates
                     if getattr(update, "tool_call_id", None) == start.tool_call_id and update.status == "completed"]
        assert settled.title == start.title
        assert "private server notice" not in repr(client.updates)
        restored = ProgressClient()
        async with acp.spawn_agent_process(restored, *launch, cwd=tmp_path, env=env) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session_id, cwd=str(tmp_path), mcp_servers=[])
        assert not restored.progress.is_set()
    assert calls.read_text().splitlines() == ['["progress", {}]']


@pytest.mark.parametrize("grouped", [False, True], ids=["single", "grouped"])
async def test_acp_recovers_the_original_elicitation_after_a_process_kill(workspace, grouped):
    _question_profile(workspace)
    if grouped:
        (workspace / "question-form").touch()
    content = {"q1": ["checks", "intro"], "q2_text": FORM_NOTE} if grouped else {"q1": "brief"}
    reply = {"action": "accept", "content": content}
    first = EditorClient(workspace, hold=True, form_reply=reply)
    async with _connection(workspace, first) as (connection, process):
        session_id = await _new(connection, workspace, forms=True)
        work = asyncio.create_task(_prompt(connection, session_id, QUESTION_PROMPT))
        try:
            await asyncio.wait_for(first.question_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            [question] = turn.questions.values()
            assert not turn.question_resolutions and turn.closed is None
            assert (workspace / "requests").read_text().splitlines() == ["ask"]
            process.kill()
            await process.wait()
        finally:
            first.answer.set()
            await asyncio.gather(work, return_exceptions=True)

    resumed = EditorClient(workspace, form_reply=reply)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection, forms=True)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert not resumed.elicitations
        text = _messages(resumed, "agent_message_chunk")
        assert question["question_id"][:12] in text and (FORM_FIRST if grouped else QUESTION_TEXT) in text
        result = await _prompt(connection, session_id, "resume")
        assert result.stop_reason == "end_turn" and "wairu.dev/pendingQuestion" not in result.field_meta

    assert resumed.elicitations == first.elicitations
    [(message, mode, address)] = resumed.elicitations
    assert mode.session_id == session_id
    assert address == {"turnId": turn.id, "questionId": question["question_id"],
                       "at": question["sequence"], "deadlineMs": question["deadline_ms"]}
    fields = mode.requested_schema.model_dump(by_alias=True, exclude_none=True)["properties"]
    if grouped:
        assert fields["q1"]["type"] == "array" and fields["q2_text"]["title"] == FORM_LAST
        assert [choice["const"] for choice in fields["q1"]["items"]["anyOf"]] == ["intro", "checks"]
        assert FORM_NOTE not in _messages(resumed, "user_message_chunk")
    else:
        assert message == QUESTION_TEXT
        assert fields["q1"]["title"] == "Response"
        assert [choice["title"] for choice in fields["q1"]["oneOf"]] == ["Brief", "Full"]
    assert any(update.session_update == "tool_call" and update.status == "pending"
               and update.tool_call_id == mode.tool_call_id for _, update in resumed.updates)
    assert any(update.session_update == "tool_call_update" and update.status == "completed"
               and update.tool_call_id == mode.tool_call_id for _, update in resumed.updates)
    turn.load()
    assert turn.closed and len(turn.question_resolutions) == 1
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
    assert not first.permissions and not resumed.permissions


@pytest.mark.parametrize("form_reply", [None, {"action": "decline"}, {"action": "accept", "content": {"q1": "invalid"}}],
                         ids=["unsupported", "declined", "invalid-form"])
async def test_acp_text_answer_continues_the_same_parked_question(workspace, form_reply):
    _question_profile(workspace)
    trace_dir = workspace / "traces"
    trace_dir.mkdir()
    client = EditorClient(workspace, form_reply=form_reply)
    async with _connection(workspace, client, "--trace-dir=traces") as (connection, _):
        session_id = await _new(connection, workspace, forms=form_reply is not None)
        parked = await _prompt(connection, session_id, QUESTION_PROMPT)
        assert parked.stop_reason == "end_turn"
        address = parked.field_meta["wairu.dev/pendingQuestion"]
        turn = _turn(workspace, session_id)
        [question] = turn.questions.values()
        assert address["questionId"] == question["question_id"]
        assert bool(client.elicitations) == (form_reply is not None)
        assert not turn.closed and not turn.question_resolutions
        token = address["questionId"][:12]
        assert QUESTION_TEXT in _messages(client, "agent_message_chunk")
        for invalid in (
            '/answer wrong {"choice_id":"brief"}',
            f'/answer {token} {{"choice_id":"invalid"}}',
            f'/answer {token} not-json',
            "A new task while a question is pending",
        ):
            with pytest.raises(acp.RequestError) as rejected:
                await _prompt(connection, session_id, invalid)
            assert rejected.value.code == -32602
        assert (workspace / "requests").read_text().splitlines() == ["ask"]
        result = await _prompt(connection, session_id, f'answer {token} {{"choice_id":"brief"}}')
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == turn.id
    turn.load()
    [resolution] = turn.question_resolutions.values()
    assert resolution["answer"] == {"choice_id": "brief"}
    paths = [trace_dir / reply.field_meta["wairu.dev/trace"]["file"] for reply in (parked, result)]
    assert len(set(paths)) == 2 and set(paths) == set(trace_dir.glob("*.jsonl"))
    report = inspect_timeline(paths, journal=turn.journal, workspace=str(workspace))
    assert [capture["exit_code"] for capture in report["captures"]] == [1, 0]
    question_entries = [row for row in report["events"] if row["kind"].startswith("question.")]
    assert [row["kind"] for row in question_entries] == ["question.requested", "question.resolved"]
    assert question_entries[-1]["outcome"] == "answered"
    assert QUESTION_TEXT not in json.dumps(report) and "choice_id" not in json.dumps(report)
    assert turn.closed["response"] == "Prepared the brief summary."
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
    assert len([update for _, update in client.updates if update.session_update == "tool_call"]) == 1


async def test_acp_grouped_text_answer_reopens_after_the_editor_exits(workspace):
    _question_profile(workspace)
    (workspace / "question-form").touch()
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        parked = await _prompt(connection, session_id, QUESTION_PROMPT)
        address = parked.field_meta["wairu.dev/pendingQuestion"]
    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        answer = {"answers": [
            {"id": "sections", "answer": {"choice_ids": ["intro", "checks"]}},
            {"id": "note", "answer": {"text": FORM_NOTE}},
        ]}
        text = _messages(resumed, "agent_message_chunk")
        assert FORM_FIRST in text and FORM_LAST in text and address["questionId"][:12] in text
        result = await _prompt(connection, session_id, f'/answer {address["questionId"]} {json.dumps(answer)}')
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == address["turnId"]
    assert _turn(workspace, session_id).closed["response"] == "Prepared the selected sections and note."
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


async def test_acp_form_races_the_companion_answer_on_the_same_receipt(workspace):
    _question_profile(workspace)
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1": "full"}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        work = asyncio.create_task(_prompt(connection, session_id, QUESTION_PROMPT))
        try:
            await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            [question] = turn.questions.values()
            host = HostService(turn.journal, turn.workspace)
            companion = host.call("question.answer", {"turn_id": turn.id, "question_id": question["question_id"],
                                                       "at": question["sequence"], "command_id": "c" * 32,
                                                       "answer": {"choice_id": "brief"}})
            editor.answer.set()
            assert (await work).stop_reason == "end_turn"
        finally:
            editor.answer.set()
    turn.load()
    [resolution] = turn.question_resolutions.values()
    assert resolution["command_id"] == companion["command_id"]
    assert resolution["answer"] == {"choice_id": "brief"}
    assert turn.closed["response"] == "Prepared the brief summary."
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


@pytest.mark.parametrize("native", [False, True], ids=["parked-composer", "native-form"])
async def test_acp_stops_a_turn_at_the_original_question(workspace, native):
    _question_profile(workspace)
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1": "brief"}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=native)
        if native:
            work = asyncio.create_task(_prompt(connection, session_id, QUESTION_PROMPT))
            try:
                await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
                await connection.cancel(session_id)
                assert (await work).stop_reason == "cancelled"
            finally:
                editor.answer.set()
        else:
            parked = await _prompt(connection, session_id, QUESTION_PROMPT)
            token = parked.field_meta["wairu.dev/pendingQuestion"]["questionId"][:12]
            stopped = await _prompt(connection, session_id, f"cancel {token}")
            assert stopped.stop_reason == "cancelled"
    turn = _turn(workspace, session_id)
    assert turn.cancelled and turn.archived and not turn.question_resolutions and not turn.closed
    assert (workspace / "requests").read_text().splitlines() == ["ask"]


async def test_acp_expiry_completes_while_the_editor_holds_the_form(workspace):
    _question_profile(workspace)
    (workspace / "expire-question").touch()
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1": "brief"}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        work = asyncio.create_task(_prompt(connection, session_id, QUESTION_PROMPT))
        try:
            await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
            assert (await work).stop_reason == "end_turn"
        finally:
            editor.answer.set()
    turn = _turn(workspace, session_id)
    [resolution] = turn.question_resolutions.values()
    assert resolution["state"] == "expired" and "answer" not in resolution
    assert turn.closed["response"] == "The format question expired."
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


async def test_acp_composer_answers_the_live_terminal_owner(workspace, monkeypatch):
    monkeypatch.setenv("HOME", str(workspace))
    profile = [*_question_profile(workspace), "--no-tui"]
    owner, _, output = _start(workspace, profile, initial=QUESTION_PROMPT)
    try:
        await asyncio.to_thread(_eventually, owner, output, (workspace / "question-displayed").exists)
        turn = _turn(workspace, "owner")
        [question] = turn.questions.values()
        token = question["question_id"][:12]
        editor = EditorClient(workspace)
        async with _connection(workspace, editor) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id="owner", cwd=str(workspace), mcp_servers=[])
            assert token in _messages(editor, "agent_message_chunk")
            result = await _prompt(connection, "owner", f'/answer {token} {{"choice_id":"brief"}}')
            assert result.field_meta["wairu.dev/questionCommand"]["state"] == "answered"
            assert result.field_meta["wairu.dev/turnId"] == turn.id
        code, text, error = await asyncio.to_thread(output.get, timeout=20)
        assert code == 0 and "Prepared the brief summary" in text, (text, error)
    finally:
        await asyncio.to_thread(_stop, owner, output)
    turn.load()
    assert turn.closed and len(turn.question_resolutions) == 1
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


@pytest.mark.parametrize("forms", [False, True], ids=["composer", "native"])
async def test_acp_late_background_answer_after_reconnect(workspace, forms):
    _background_profile(workspace)
    editor = EditorClient(workspace)
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=forms)
        result = await _prompt(connection, session_id, QUESTION_PROMPT)
        assert result.stop_reason == "end_turn" and not editor.elicitations
        origin = _turn(workspace, session_id)
        _, window = _background_window(workspace, origin)
        address = _background_address(window)
        assert address in _messages(editor, "agent_message_chunk")
    assert origin.closed["response"] == "Continuing while the note is pending."
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]

    reopened = EditorClient(workspace, form_reply={"action": "accept", "content": {"q1_text": BACKGROUND_ANSWER}})
    async with _connection(workspace, reopened) as (connection, _):
        await _initialize(connection, forms=forms)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert address in _messages(reopened, "agent_message_chunk")
        listing = await _prompt(connection, session_id, "questions")
        [offer] = listing.field_meta["wairu.dev/backgroundQuestions"]["questions"]
        assert _background_address(offer) == address and offer["state"] == "open"
        other = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
        submit = f"answer {address} {json.dumps(_BACKGROUND_REPLY)}"
        for scope, invalid in (
            (other, submit),
            (session_id, f"question {address.rsplit('@', 1)[0]}@{window['at'] + 1}"),
            (session_id, f"answer {address} {{}}"),
        ):
            with pytest.raises(acp.RequestError) as rejected:
                await _prompt(connection, scope, invalid)
            assert rejected.value.code == -32602
        result = await _prompt(connection, session_id, "question" if forms else f"question {address}")
        if forms:
            [(_, mode, metadata)] = reopened.elicitations
            assert mode.session_id == session_id and mode.tool_call_id is None
            assert metadata == {"turnId": origin.id, "questionId": window["question_id"], "at": window["at"],
                                "stage": "background", "deadlineMs": window["deadline_ms"],
                                "answerDeadlineMs": window["answer_deadline_ms"]}
            assert BACKGROUND_TEXT == mode.requested_schema.properties["q1_text"].title
        else:
            assert not reopened.elicitations
            assert result.field_meta["wairu.dev/backgroundQuestion"]["at"] == window["at"]
            assert BACKGROUND_TEXT in _messages(reopened, "agent_message_chunk")
            result = await _prompt(connection, session_id, submit)
        receipt = result.field_meta["wairu.dev/questionCommand"]
        assert receipt["followup_turn_id"] == result.field_meta["wairu.dev/turnId"]
        assert receipt["state"] == "admitted"
        assert BACKGROUND_RESULT in _messages(reopened, "agent_message_chunk")
        assert _messages(reopened, "user_message_chunk").endswith(f"Background answer\n\n{BACKGROUND_TEXT}\n{BACKGROUND_ANSWER}")
        replayed = await _prompt(connection, session_id, submit)
        assert replayed.field_meta["wairu.dev/questionCommand"] == receipt
        with pytest.raises(acp.RequestError) as exhausted:
            await _prompt(connection, session_id, "resume")
        assert exhausted.value.code == -32602
    followup = _read_followup(workspace, origin, receipt["followup_turn_id"])
    assert followup.opened["background_reply"] == {
        "origin": origin.id, "question_id": window["question_id"], "at": window["at"], "command_id": receipt["command_id"],
    }
    assert followup.closed["response"] == BACKGROUND_RESULT
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


async def test_acp_background_pages_survive_a_cold_reconnect_and_preserve_exact_scope(workspace):
    _background_profile(workspace)
    initial = EditorClient(workspace)
    async with _connection(workspace, initial) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        earlier = await _seed_background_windows(workspace, session_id, 16)
        result = await _prompt(connection, session_id, QUESTION_PROMPT)
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        origin = CodingReceipts(journal, str(workspace), result.field_meta["wairu.dev/turnId"], parent=session_id)
        origin.load()
        _, window = _background_window(workspace, origin)
        first = (await _prompt(connection, session_id, "questions")).field_meta["wairu.dev/backgroundQuestions"]
        assert [item["question_id"] for item in first["questions"]] == [row["question_id"] for row in earlier[:8]]
        assert first["has_more"] and first["nextPage"] in _messages(initial, "agent_message_chunk")
        assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]

    [newer] = await _seed_background_windows(workspace, session_id, 1)
    reopened = EditorClient(workspace, form_reply={"action": "accept", "content": {"q1_text": BACKGROUND_ANSWER}})
    async with _connection(workspace, reopened) as (connection, _):
        await _initialize(connection, forms=True)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        other = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
        token = first["nextPage"].split()[-1]
        for scope, command in (
            (other, first["nextPage"]),
            (session_id, f"questions {earlier[0]['turn_id']} {token}"),
            (session_id, "questions page invalid"),
        ):
            with pytest.raises(acp.RequestError) as refused:
                await _prompt(connection, scope, command)
            assert refused.value.code == -32602

        second = (await _prompt(connection, session_id, first["nextPage"])).field_meta["wairu.dev/backgroundQuestions"]
        assert [item["question_id"] for item in second["questions"]] == [row["question_id"] for row in earlier[8:]]
        third = (await _prompt(connection, session_id, second["nextPage"])).field_meta["wairu.dev/backgroundQuestions"]
        assert not third["has_more"] and "nextPage" not in third
        [last] = third["questions"]
        address = _background_address(last)
        assert address == _background_address(window)
        assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
        result = await _prompt(connection, session_id, f"question {address}")
        [(_, _, metadata)] = reopened.elicitations
        assert metadata["questionId"] == last["question_id"] and metadata["at"] == last["at"]
        receipt = result.field_meta["wairu.dev/questionCommand"]
        assert receipt["state"] == "admitted"
        latest = (await _prompt(connection, session_id, f"questions {newer['turn_id']}")).field_meta[
            "wairu.dev/backgroundQuestions"
        ]
        assert [item["question_id"] for item in latest["questions"]] == [newer["question_id"]]
    followup = _read_followup(workspace, origin, receipt["followup_turn_id"])
    assert followup.closed["response"] == BACKGROUND_RESULT
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


async def test_acp_queued_background_answer_waits_for_a_client_prompt_and_recovers_admission(workspace):
    _background_profile(workspace)
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, QUESTION_PROMPT)
    origin = _turn(workspace, session_id)
    host, window = _background_window(workspace, origin)
    receipt = host.call("question.background.answer", {
        "turn_id": origin.id, "question_id": window["question_id"], "at": window["at"],
        "command_id": "c0ffee00000000000000000000000000", "answer": _BACKGROUND_REPLY,
    })
    turn_id = receipt["followup_turn_id"]

    cut_client = EditorClient(workspace)
    async with _connection(workspace, cut_client, "background-admitted") as (connection, process):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert "A background answer is queued." in _messages(cut_client, "agent_message_chunk")
        assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
        listing = await _prompt(connection, session_id, "questions")
        assert listing.field_meta["wairu.dev/backgroundQuestions"]["followupTurnId"] == turn_id
        draft = await _prompt(connection, session_id, LOCAL_DRAFT)
        assert draft.field_meta["wairu.dev/turnId"] != turn_id
        assert "Local draft completed." in _messages(cut_client, "agent_message_chunk")
        assert _background_window(workspace, origin)[1]["state"] == "queued"
        work = asyncio.create_task(_prompt(connection, session_id, "resume"))
        try:
            async with asyncio.timeout(20):
                while not (workspace / "editor-background-admitted").exists():
                    assert not work.done(), work.exception()
                    await asyncio.sleep(0.05)
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    followup = _read_followup(workspace, origin, turn_id)
    assert followup.opened["background_reply"]["command_id"] == receipt["command_id"]
    assert not followup.closed and not followup.steps
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]

    resumed = EditorClient(workspace)
    async with _connection(workspace, resumed) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        replayed = _messages(resumed, "user_message_chunk")
        assert f"Background answer\n\n{BACKGROUND_TEXT}\n{BACKGROUND_ANSWER}" in replayed
        assert '"origin_turn"' not in replayed
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == turn_id
        assert BACKGROUND_RESULT in _messages(resumed, "agent_message_chunk")
    followup.load()
    assert followup.closed["response"] == BACKGROUND_RESULT
    assert _background_window(workspace, origin)[1] == {**receipt, "state": "admitted"}
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]


async def test_acp_timed_background_form_expires_into_a_new_answer_revision(workspace):
    _background_profile(workspace)
    (workspace / "timed-background").touch()
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1_text": BACKGROUND_ANSWER}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        work = asyncio.create_task(_prompt(connection, session_id, QUESTION_PROMPT))
        try:
            await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
            assert (await work).stop_reason == "end_turn"
        finally:
            editor.answer.set()
        [(_, mode, opened)] = editor.elicitations
        assert mode.tool_call_id and opened["stage"] == "foreground"
        origin = _turn(workspace, session_id)
        _, window = _background_window(workspace, origin)
        assert window["question_id"] == opened["questionId"] and window["at"] > opened["at"]
        assert window["answer_deadline_ms"] > opened["deadlineMs"]
        stale = _background_address({**window, "at": opened["at"]})
        with pytest.raises(acp.RequestError) as rejected:
            await _prompt(connection, session_id, f"answer {stale} {json.dumps(_BACKGROUND_REPLY)}")
        assert rejected.value.code == -32602
        assert _background_window(workspace, origin)[1]["state"] == "open"
        result = await _prompt(connection, session_id, f"answer {_background_address(window)} {json.dumps(_BACKGROUND_REPLY)}")
        assert result.field_meta["wairu.dev/questionCommand"]["state"] == "admitted"
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


async def test_acp_background_form_cancellation_leaves_original_window_open(workspace):
    _background_profile(workspace)
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1_text": BACKGROUND_ANSWER}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        await _prompt(connection, session_id, QUESTION_PROMPT)
        origin = _turn(workspace, session_id)
        _, window = _background_window(workspace, origin)
        work = asyncio.create_task(_prompt(connection, session_id, f"question {_background_address(window)}"))
        try:
            await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
            await connection.cancel(session_id)
            assert (await work).stop_reason == "cancelled"
        finally:
            editor.answer.set()
        assert _background_window(workspace, origin)[1] == window
    origin.load()
    assert origin.closed and not origin.cancelled
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


async def test_acp_background_form_releases_editor_when_companion_answers_first(workspace):
    _background_profile(workspace)
    editor = EditorClient(workspace, hold=True, form_reply={"action": "accept", "content": {"q1_text": "Later answer"}})
    async with _connection(workspace, editor) as (connection, _):
        session_id = await _new(connection, workspace, forms=True)
        await _prompt(connection, session_id, QUESTION_PROMPT)
        origin = _turn(workspace, session_id)
        host, window = _background_window(workspace, origin)
        work = asyncio.create_task(_prompt(connection, session_id, "question"))
        try:
            await asyncio.wait_for(editor.question_ready.wait(), timeout=15)
            receipt = host.call("question.background.answer", {
                "turn_id": origin.id, "question_id": window["question_id"], "at": window["at"],
                "command_id": "c0ffee00000000000000000000000000", "answer": _BACKGROUND_REPLY,
            })
            released = await asyncio.wait_for(work, timeout=5)
            assert released.stop_reason == "end_turn" and released.field_meta["wairu.dev/questionCommand"] == receipt
            assert _background_window(workspace, origin)[1] == receipt
        finally:
            editor.answer.set()
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == receipt["followup_turn_id"]
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


async def test_acp_advises_only_subscribed_idle_editors_of_a_queued_background_answer(workspace):
    _background_profile(workspace)
    informed, silent = EditorClient(workspace), EditorClient(workspace)
    async with _connection(workspace, informed) as (connection, _), _connection(workspace, silent) as (other, _):
        session_id = await _new(connection, workspace, notices=True)
        await _prompt(connection, session_id, QUESTION_PROMPT)
        origin = _turn(workspace, session_id)
        host, window = _background_window(workspace, origin)
        await _initialize(other)
        await other.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        other_session = (await other.new_session(cwd=str(workspace), mcp_servers=[])).session_id
        receipt = host.call("question.background.answer", {
            "turn_id": origin.id, "question_id": window["question_id"], "at": window["at"],
            "command_id": "c0ffee00000000000000000000000000", "answer": _BACKGROUND_REPLY,
        })
        await asyncio.wait_for(informed.background_notice.wait(), timeout=10)
        await asyncio.sleep(1.1)
        [(destination, notice)] = [(sid, item) for sid, item in informed.updates if item.session_update == "notice"]
        assert destination == session_id and notice.title == "Wairu received a background answer" and not notice.field_meta
        assert not silent.background_notice.is_set()
        assert len(origin.journal.streams(str(workspace), "coding")) == 1
        assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
        empty = await _prompt(other, other_session, "questions")
        assert empty.field_meta["wairu.dev/backgroundQuestions"] == {"questions": [], "has_more": False}
        result = await _prompt(other, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == receipt["followup_turn_id"]
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


def _queue_companion_prompt(host, origin, text):
    page = host.call("conversation.transcript", {"anchor_turn_id": origin.id, "limit": 80})
    return host.call("turn.submit", {"anchor_turn_id": origin.id, "command_id": uuid4().hex,
                                    "at": page["next_after"], "text": text})


@pytest.mark.parametrize("structured", [False, True], ids=["text", "schema"])
async def test_acp_companion_prompt_recovers_admission_and_fences_other_sessions(workspace, structured):
    from wairu.sessions.response_schema import ResponseSchema

    document = {"const": {"finding": "Fresh attached prompt completed."}}
    if structured:
        (workspace / "structured-companion").touch()
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
    first = EditorClient(workspace)
    superseded_text = "A companion prompt that loses to an editor draft."
    async with _connection(workspace, first) as (connection, _):
        session_id = await _new(connection, workspace, notices=True)
        await _prompt(connection, session_id, LOCAL_DRAFT)
        origin = _turn(workspace, session_id)
        host = HostService(origin.journal, origin.workspace)
        old = _queue_companion_prompt(host, origin, superseded_text)
        await asyncio.wait_for(first.submission_notice.wait(), timeout=10)
        [(destination, notice)] = [(sid, item) for sid, item in first.updates if item.session_update == "notice"]
        assert destination == session_id and f"resume {old['turn_id']}" in notice.description
        assert superseded_text not in notice.model_dump_json()
        assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
        await _prompt(connection, session_id, LOCAL_DRAFT)
        assert host.call("turn.submit.status", {"anchor_turn_id": origin.id, "command_id": old["command_id"]}) == {
            **old, "state": "superseded",
        }
        if structured:
            page = host.call("conversation.transcript", {"anchor_turn_id": origin.id})
            client_env = {**os.environ, "HOME": str(workspace)}
            command = [str(Path(sys.executable).with_name("wairu")), "host"]
            async with connect_host(workspace, command=command, env=client_env) as client:
                assert client.hello["response_schema"] == 1
                queued = await client.submit_turn(origin.id, uuid4().hex, at=page["next_after"], text=FRESH_ATTACHED,
                                                  response_schema=document)
        else:
            queued = _queue_companion_prompt(host, origin, FRESH_ATTACHED)

    cut_client = EditorClient(workspace)
    turn_id = queued["turn_id"]
    expected = {"commandId": queued["command_id"], "turnId": turn_id, "at": queued["at"]}
    if structured:
        expected["responseSchemaSha256"] = queued["response_schema_sha256"]
        assert expected["responseSchemaSha256"] == ResponseSchema(document).digest
    async with _connection(workspace, cut_client, "submission-admitted") as (connection, process):
        foreign = await _new(connection, workspace)
        loaded = await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert loaded.field_meta["wairu.dev/promptSubmission"] == {**expected, "state": "queued"}
        replay = _messages(cut_client, "agent_message_chunk")
        assert f"\n\nA companion prompt is queued. Enter `resume {turn_id}`" in replay
        for selector, selected_session in ((old["turn_id"], session_id), (turn_id, foreign)):
            with pytest.raises(acp.RequestError) as rejected:
                await _prompt(connection, selected_session, f"resume {selector}")
            assert rejected.value.code == -32602
        assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, LOCAL_DRAFT]
        work = asyncio.create_task(_prompt(connection, session_id, f"resume {turn_id}"))
        try:
            async with asyncio.timeout(20):
                while not (workspace / "editor-submission-admitted").exists():
                    assert not work.done(), work.exception()
                    await asyncio.sleep(0.05)
            process.kill()
            await process.wait()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    followup = _read_followup(workspace, origin, turn_id)
    assert followup.opened["submission_id"] == queued["command_id"] and not followup.steps
    if structured:
        assert followup.response_schema.document == document
    assert host.call("turn.submit.status", {"anchor_turn_id": origin.id, "command_id": queued["command_id"]}) == {
        **queued, "state": "admitted",
    }
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, LOCAL_DRAFT]

    recovered = EditorClient(workspace)
    outcomes = []
    async with _connection(workspace, recovered) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, f"resume {turn_id}")
        assert result.field_meta["wairu.dev/turnId"] == turn_id
        assert result.field_meta["wairu.dev/promptSubmission"] == {**expected, "state": "admitted"}
        with pytest.raises(acp.RequestError) as settled:
            await _prompt(connection, session_id, f"resume {turn_id}")
        assert settled.value.code == -32602
        if structured:
            validation = result.field_meta["wairu.dev/responseValidation"]
            assert validation["status"] == "valid"
            outcomes.append((turn_id, {"structured_response": document["const"], "response_validation": validation}))
            blocks = [schema.TextContentBlock(text=STRUCTURED_ACP_PROMPT)]
            for request, wanted in (({"type": "null"}, "valid"), (False, "invalid_response")):
                reply = await asyncio.wait_for(
                    connection.prompt(session_id, blocks, **{"wairu.dev/responseSchema": request}), timeout=30,
                )
                validation = reply.field_meta["wairu.dev/responseValidation"]
                assert validation["status"] == wanted
                closed = host.call("session.transcript", {"turn_id": reply.field_meta["wairu.dev/turnId"]})["records"][-1]
                assert closed["kind"] == "turn.closed" and closed["response_validation"] == validation
                if wanted == "valid":
                    assert json.loads(closed["text"]) is None and validation["repair_attempts"] == 0
                    outcome = {"structured_response": None, "response_validation": validation}
                else:
                    assert "valid structured response" in closed["text"] and validation["repair_attempts"] == 1
                    outcome = {"response_validation": validation}
                outcomes.append((reply.field_meta["wairu.dev/turnId"], outcome))
    if outcomes:
        client_env = {**os.environ, "HOME": str(workspace)}
        command = [str(Path(sys.executable).with_name("wairu")), "host"]
        async with connect_host(workspace, command=command, env=client_env, read_only=True) as client:
            for source, outcome in outcomes:
                settled = host.call("session.transcript", {"turn_id": source})["records"][-1]
                assert await client.read_structured_response(
                    source, settled["seq"], expected_schema_sha256=outcome["response_validation"]["schema_sha256"],
                ) == outcome
    assert _messages(recovered, "user_message_chunk").count(FRESH_ATTACHED) == 1
    followup.load()
    if structured:
        assert followup.closed["structured_response"] == document["const"]
        assert _messages(recovered, "agent_message_chunk").count("null") == 1
    else:
        assert followup.closed["response"] == "Fresh attached prompt completed."
    assert followup.closed["response"] in _messages(recovered, "agent_message_chunk")
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, LOCAL_DRAFT, FRESH_ATTACHED]


@pytest.mark.parametrize("automatic", [False, True], ids=["configured-default", "automatic-lane"])
async def test_acp_native_structured_correction_matches_typed_companion_result(tmp_path, automatic):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.response_schema import ResponseSchema

    (tmp_path / "source.txt").write_text("Visible source for the editor.\n", encoding="utf-8")
    document = {"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]}
    expected = {"finding": "The editor received verified evidence."}
    native = ResponseSchema(document)
    repair_format = None if automatic else native.native_repair_format()
    effective_model = "routed-editor-model" if automatic else replacement.MODEL
    formatted = []

    class StructuredScript(Script):
        def answer(self, body):
            messages = body["messages"]
            if replacement.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Editor fixture"
            assert body["model"] == effective_model
            formatted.append(body.get("response_format"))
            feedback = [row for row in messages if row["role"] == "tool"]
            if not feedback:
                return "inspect-source", "read_file_lines", {"path": "source.txt", "limit": 1}
            assert "Visible source for the editor." in feedback[-1]["content"]
            if len(formatted) == 2:
                return '{"finding":7}'
            assert len(formatted) == 3 and not body.get("tools")
            return json.dumps(expected)

    fixture = StructuredScript()
    launcher = str(Path(sys.executable).with_name("wairu"))
    with replacement.serve(fixture) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        config = profile.read_text().replace('default_provider="deepseek"', 'default_provider="schema-peer"')
        config = config.replace('[providers.deepseek]',
                                '[providers.schema-peer]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536')
        config += "interactive_native_response_repair=true\n"
        if automatic:
            config += ('[routing]\nenabled=true\ndefault_lane="editor"\n[routing.lanes]\n'
                       f'editor="vllm:{effective_model}#schema-peer"\n')
        profile.write_text(config)
        editor = EditorClient(tmp_path)
        async with acp.spawn_agent_process(editor, launcher, *flags[:2], "acp", cwd=tmp_path,
                                           env=env, use_unstable_protocol=True) as (connection, _):
            session = await _new(connection, tmp_path)
            message = schema.TextContentBlock(text="Use the source to produce one editor finding.")
            reply = await asyncio.wait_for(
                connection.prompt(session, [message], **{"wairu.dev/responseSchema": document}), timeout=50,
            )
        validation = reply.field_meta["wairu.dev/responseValidation"]
        assert validation == {"status": "valid", "repair_attempts": 1, "schema_sha256": native.digest}
        assert formatted == [None, None, repair_format] and not fixture.failures
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = CodingReceipts(journal, str(tmp_path), reply.field_meta["wairu.dev/turnId"])
        turn.load()
        assert turn.status().get("response_repair_format") == ("json_schema" if repair_format else None)
        async with connect_host(tmp_path, command=(launcher, "host"), env=env, read_only=True) as client:
            assert await client.read_structured_response(
                turn.id, turn.tail, expected_schema_sha256=native.digest,
            ) == {"structured_response": expected, "response_validation": validation}


async def test_acp_darwin_rechecks_an_approved_buffer_and_resumes_the_original_schema(tmp_path, monkeypatch):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.response_schema import ResponseSchema

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    project = tmp_path / "project"
    project.mkdir()
    target = project / "answer.py"
    target.write_text("value = 1\n")
    response_schema = ResponseSchema({"type": "object", "properties": {"finding": {"type": "string"}},
                                      "required": ["finding"]})
    turn_value = {"finding": "The approved edit is present."}
    repair_started, release = Event(), Event()
    repairs = []

    def wait_for_loss():
        repair_started.set()
        release.wait(timeout=120)
        return None

    fixture = Script()

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Apply the exact edit.\n2. Return the finding."
        if "The previous final answer did not satisfy the JSON Schema" in messages:
            assert body["response_format"] == response_schema.native_repair_format()
            assert not body.get("tools") and "value = 2" in target.read_text()
            repairs.append(body)
            return wait_for_loss if len(repairs) == 1 else json.dumps(turn_value)
        if target.read_text() == "value = 1\n":
            return "fixture-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
        return 'Final Answer: {"finding":7}'

    fixture.answer = answer
    launcher = str(Path(sys.executable).with_name("wairu"))
    capabilities = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=True))
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = profile.read_text().replace('default_provider="deepseek"', 'default_provider="schema-peer"')
        config = config.replace('[providers.deepseek]',
                                '[providers.schema-peer]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536')
        config = config.replace('tool_loop="coding"', 'tool_loop="coding"\ninteractive_native_response_repair=true')
        profile.write_text(config)
        flags = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(client, command=flags):
            return acp.spawn_agent_process(client, *command, cwd=project, env=env, use_unstable_protocol=True)

        async def initialize(connection):
            init = await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=capabilities), 25)
            assert init.agent_capabilities.field_meta["wairu.dev/engine"] == "darwin"
            assert init.agent_capabilities.prompt_capabilities.image is True

        async def reopen(connection):
            await initialize(connection)
            return await connection.load_session(session_id=session_id, cwd=str(project), mcp_servers=[])

        held = EditorClient(project, hold=True)
        async with launch(held) as (connection, _):
            await initialize(connection)
            created = await connection.new_session(cwd=str(project), mcp_servers=[])
            session_id = created.session_id
            prompt = schema.TextContentBlock(text="Apply the exact edit and return one finding.")
            work = asyncio.create_task(connection.prompt(
                session_id, [prompt], **{"wairu.dev/responseSchema": response_schema.document},
            ))
            try:
                await asyncio.wait_for(held.patch_ready.wait(), timeout=45)
                await connection.cancel(session_id)
                cancelled = await asyncio.wait_for(work, timeout=15)
                assert cancelled.stop_reason == "cancelled"
            finally:
                held.allow.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        turn_id = cancelled.field_meta["wairu.dev/turnId"]
        assert target.read_text() == "value = 1\n" and held.buffer_reads == []

        dirty = EditorClient(project, dirty=True)
        async with launch(dirty) as (connection, _):
            loaded = await reopen(connection)
            assert loaded.field_meta["wairu.dev/darwinRecovery"]["pending_approval"]["decision"] == "waiting"
            stopped = await _prompt(connection, session_id, "/resume", timeout=55)
            assert stopped.field_meta["wairu.dev/turnId"] == turn_id
            assert stopped.field_meta["wairu.dev/darwinRecovery"]["pending_approval"]["decision"] == "approved"
        assert target.read_text() == "value = 1\n" and len(dirty.permissions) == 1
        assert dirty.permissions[0].tool_call_id == held.permissions[0].tool_call_id
        assert dirty.buffer_reads == [str(target)] and "Editor buffer differs" in _messages(dirty, "agent_message_chunk")

        def try_terminal_recovery():
            command = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--session", session_id, "--no-tui"]
            terminal_env = {**env, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"}
            with Peer(command, terminal_env, project, 60, tmp_path / "terminal-refusal.log") as terminal:
                terminal.terminal(f"wairu [{session_id[:8]}]".encode(), b"Type ")
                terminal.send(b"/resume-turn\r")
                terminal.terminal(b"original editor or terminal surface")
                terminal.send(b"/quit\r")
                assert terminal.process.wait(timeout=15) == 0

        await asyncio.to_thread(try_terminal_recovery)
        assert target.read_text() == "value = 1\n"
        async with launch(EditorClient(project), (*flags[:-1], "lite")) as (connection, _):
            await _initialize(connection)
            with pytest.raises(acp.RequestError):
                await connection.load_session(session_id=session_id, cwd=str(project), mcp_servers=[])

        resumed = EditorClient(project)
        async with launch(resumed) as (connection, process):
            await reopen(connection)
            work = asyncio.create_task(_prompt(connection, session_id, "/resume", timeout=90))
            try:
                assert await asyncio.to_thread(repair_started.wait, 65)
                process.kill()
                await process.wait()
            finally:
                release.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        assert target.read_text() == "value = 2\n"
        assert resumed.permissions == [] and resumed.buffer_reads == [str(target)]

        recovered = EditorClient(project)
        async with launch(recovered) as (connection, _):
            loaded = await reopen(connection)
            status = loaded.field_meta["wairu.dev/darwinRecovery"]
            assert status["turn_id"] == turn_id and status["response_repair_format"] == "json_schema"
            attempt = status["pending_provider_at"]
            with pytest.raises(acp.RequestError, match="Invalid params") as refused:
                await _prompt(connection, session_id, "/resume")
            assert "unconfirmed" in refused.value.data["message"] and len(repairs) == 1
            with pytest.raises(acp.RequestError):
                await _prompt(connection, session_id, f"/retry-provider {uuid4().hex} {attempt}")
            reply = await _prompt(connection, session_id, f"/retry-provider {turn_id} {attempt}", timeout=60)
        assert reply.field_meta["wairu.dev/responseValidation"]["status"] == "valid"
        assert len(repairs) == 2 and repairs[0] == repairs[1] and not fixture.failures
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = find_darwin_recording(turn_id, journal=journal, workspace=str(project), include_interactive=True)
        turn.load()
        assert turn.completed["structured_response"] == turn_value and turn.opening["editor_buffer_guard"]
        assert len([effect for effect in turn.native_effects.values() if effect["tool"] == "patch_file"]) == 1
        async with connect_host(project, command=(launcher, "host"), env=env, read_only=True) as companion:
            settled = await companion.read_structured_response(turn_id, turn.writer.tail)
            assert settled["structured_response"] == turn_value


async def test_acp_darwin_archives_reviewed_turn_and_keeps_settled_dialogue(tmp_path):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording

    workspace = tmp_path / "project"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    original_prompt = "Remember the project code name alder."
    interrupted_prompt = "Apply the edit for experiment juniper."
    later_prompt = "Report the project code name and the current file state."
    reply_blocked, release = Event(), Event()
    provider = Script()
    lose_archive_reply = """\
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

abandon = DarwinRecording.abandon

async def cut(self, cursor):
    await abandon(self, cursor)
    os._exit(71)

DarwinRecording.abandon = cut
main()
"""

    def hold_response():
        reply_blocked.set()
        release.wait(timeout=120)
        return None

    def answer(body):
        history = json.dumps(body["messages"])
        planning = "strategic planning agent" in history
        if later_prompt in history:
            assert interrupted_prompt not in history and "alder" in history
            assert target.read_text() == "value = 2\n"
            return "1. Report the known code name and file." if planning else "Final Answer: alder, value 2."
        if interrupted_prompt in history:
            if planning:
                return "1. Apply the edit.\n2. Report the result."
            if target.read_text() == "value = 1\n":
                return "archive-edit", "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            return hold_response
        assert original_prompt in history
        return "1. Save the name in a response." if planning else "Final Answer: The code name is alder."

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(editor, *, lose_reply=False):
            command = (sys.executable, "-B", "-c", lose_archive_reply, *args[1:]) if lose_reply else args
            return acp.spawn_agent_process(editor, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        async def initialize(connection):
            capabilities = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=True))
            await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=capabilities), 25)

        async def load(connection):
            await initialize(connection)
            return await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])

        owner = EditorClient(workspace)
        async with launch(owner) as (connection, process):
            await initialize(connection)
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            prior = await _prompt(connection, session, original_prompt, timeout=60)
            work = asyncio.create_task(_prompt(connection, session, interrupted_prompt, timeout=90))
            try:
                assert await asyncio.to_thread(reply_blocked.wait, 60)
                assert len(owner.permissions) == 1 and target.read_text() == "value = 2\n"
                async with launch(EditorClient(workspace)) as (observer, _):
                    await load(observer)
                    response = await _prompt(observer, session, "/archive-review")
                    review = response.field_meta["wairu.dev/turnArchive"]
                    assert review["owner_active"] is True
                    turn, position = review["turn_id"], review["sequence"]
                    command = f"/archive {turn} {position}"
                    with pytest.raises(acp.RequestError) as occupied:
                        await _prompt(observer, session, command)
                    assert "coordinator owns" in occupied.value.data["message"]
                process.kill()
                await process.wait()
            finally:
                release.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        proof = target.stat().st_mtime_ns
        calls = len(provider.requests)
        replacement_editor = EditorClient(workspace)
        async with launch(replacement_editor, lose_reply=True) as (connection, process):
            await load(connection)
            response = await _prompt(connection, session, "/archive-review")
            review = response.field_meta["wairu.dev/turnArchive"]
            assert review["owner_active"] is False and review["state"] == "open" and review["sequence"] == position
            assert review["effect_counts"] == {"succeeded": 1}
            assert review["settled_prefix"]["turn_id"] == prior.field_meta["wairu.dev/turnId"]
            assert "pending_provider_at" in review["outstanding"]
            foreign = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            with pytest.raises(acp.RequestError):
                await _prompt(connection, foreign, command)
            with pytest.raises(acp.RequestError) as stale:
                await _prompt(connection, session, f"/archive {turn} {position - 1}")
            assert "journal position changed" in stale.value.data["message"]
            work = asyncio.create_task(_prompt(connection, session, command))
            try:
                assert await asyncio.wait_for(process.wait(), timeout=30) == 71
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        assert target.stat().st_mtime_ns == proof and len(provider.requests) == calls
        assert not replacement_editor.permissions and not replacement_editor.buffer_reads

        reopened = EditorClient(workspace)
        async with launch(reopened) as (connection, _):
            await load(connection)
            assert "Darwin turn archived" in _messages(reopened, "agent_message_chunk")
            response = await _prompt(connection, session, command.removeprefix("/"))
            archived = response.field_meta["wairu.dev/turnArchive"]
            assert archived == {"engine": "darwin", "turn_id": turn, "state": "archived", "sequence": position + 1}
            with pytest.raises(acp.RequestError) as refused:
                await _prompt(connection, session, "/resume")
            assert "archived" in refused.value.data["message"]
            response = await _prompt(connection, session, later_prompt, timeout=60)
            assert response.field_meta["wairu.dev/turnId"] != turn
            assert "alder, value 2." in _messages(reopened, "agent_message_chunk")
            calls = len(provider.requests)
            recovered = await _prompt(connection, session, command)
            assert recovered.field_meta["wairu.dev/turnArchive"] == archived
        assert target.stat().st_mtime_ns == proof and len(provider.requests) == calls and not provider.failures
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        saved = find_darwin_recording(turn, journal=journal, workspace=str(workspace), include_interactive=True)
        saved.load()
        assert saved.abandoned and saved.writer.tail == archived["sequence"] and len(saved.native_effects) == 1


async def test_acp_darwin_projects_committed_live_activity_and_replays_tools(tmp_path):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording

    project = tmp_path / "project"
    project.mkdir()
    target = project / "answer.py"
    target.write_text("value = 1\n")
    buffer = "EDITOR_ACTIVITY_PRIVATE_VALUE\n"
    ready_plan, release_plan = Event(), Event()
    ready_final, release_final = Event(), Event()
    final_wire = []
    script = Script()
    capability = "wairu.dev/darwinActivity"
    expected_answer = "Read the buffer and applied the edit."

    def plan():
        ready_plan.set()
        release_plan.wait(120)
        return "1. Read the unsaved buffer.\n2. Patch the file and report the result."

    def unconfirmed():
        ready_final.set()
        release_final.wait(120)
        return None

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return plan
        if buffer.strip() not in messages:
            return "read-activity", "read_editor_lines", {"path": target.name, "limit": 1}
        if target.read_text() == "value = 1\n":
            return "edit-activity", "patch_file", {"path": target.name, "old_string": "value = 1", "new_string": "value = 2"}
        final_wire.append(body)
        return unconfirmed if len(final_wire) == 1 else f"Final Answer: {expected_answer}"

    class ActivityClient(EditorClient):
        def __init__(self):
            super().__init__(project)
            self.changed = asyncio.Event()
            self.read_ready = asyncio.Event()

        async def session_update(self, session_id, update, **kwargs):
            await super().session_update(session_id, update, **kwargs)
            self.changed.set()

        async def read_text_file(self, session_id, path, **kwargs):
            if not self.buffer_reads:
                self.buffer_reads.append(path)
                self.read_ready.set()
                await self.allow.wait()
                return {"content": buffer}
            return await super().read_text_file(session_id, path, **kwargs)

        async def observed(self, test):
            async with asyncio.timeout(10):
                while True:
                    self.changed.clear()
                    for _, update in self.updates:
                        data = (getattr(update, "field_meta", None) or {}).get(capability)
                        if data is not None and test(update, data):
                            return update, data
                    await self.changed.wait()

    script.answer = answer
    with replacement.serve(script) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(client):
            return acp.spawn_agent_process(client, *args, cwd=project, env=env, use_unstable_protocol=True)

        async def initialize(connection, *, activity):
            caps = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=True),
                                             session=schema.ClientSessionCapabilities(notices=schema.NoticeCapabilities()),
                                             field_meta={capability: 1} if activity else None)
            return await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=caps), 25)

        editor = ActivityClient()
        async with launch(editor) as (connection, process):
            initialized = await initialize(connection, activity=True)
            session = (await connection.new_session(cwd=str(project), mcp_servers=[])).session_id
            work = asyncio.create_task(_prompt(connection, session, "Read the buffer and patch answer.py.", timeout=90))
            try:
                assert await asyncio.to_thread(ready_plan.wait, 60)
                notice, started = await editor.observed(lambda update, data: data["type"] == "darwin.model_started")
                assert notice.session_update == "notice" and started["phase"] == "plan"
                assert started["model_call"] == 1 and started["attempt_at"] == started["sequence"]
                assert initialized.agent_capabilities.field_meta[capability] == 1 and not work.done()
                release_plan.set()
                await asyncio.wait_for(editor.read_ready.wait(), 25)
                reading, read_start = await editor.observed(lambda update, data: (
                    update.session_update == "tool_call" and update.title == "read_editor_lines" and update.status == "in_progress"
                ))
                assert not work.done() and not editor.permissions
                editor.allow.set()
                assert await asyncio.to_thread(ready_final.wait, 35)
                assert target.read_text() == "value = 2\n" and len(editor.permissions) == 1
                patch_id = editor.permissions[0].tool_call_id
                _, read_done = await editor.observed(lambda update, data: (
                    getattr(update, "tool_call_id", None) == reading.tool_call_id and update.status == "completed"
                ))
                _, edit_done = await editor.observed(lambda update, data: (
                    getattr(update, "tool_call_id", None) == patch_id and update.status == "completed"
                ))
                assert read_start["callId"] == read_done["callId"]
                assert started["sequence"] < read_start["sequence"] < read_done["sequence"] < edit_done["sequence"]
                assert read_done["sequence"] < edit_done["reviewAt"] < edit_done["sequence"]
                process.kill()
                await process.wait()
            finally:
                release_plan.set()
                release_final.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        next_editor = ActivityClient()
        async with launch(next_editor) as (connection, _):
            initialized = await initialize(connection, activity=False)
            assert capability not in initialized.agent_capabilities.field_meta
            await connection.load_session(session_id=session, cwd=str(project), mcp_servers=[])
            cards = [update for _, update in next_editor.updates if update.session_update == "tool_call"]
            assert [(card.tool_call_id, card.status) for card in cards] == [(reading.tool_call_id, "completed"), (patch_id, "completed")]
            assert cards[0].field_meta[capability] == read_done and cards[1].field_meta[capability] == edit_done
            report = await _prompt(connection, session, "/recovery")
            status = report.field_meta["wairu.dev/darwinRecovery"]
            turn_id, attempt = status["turn_id"], status["pending_provider_at"]
            reply = await _prompt(connection, session, f"/retry-provider {turn_id} {attempt}", timeout=60)
            assert reply.stop_reason == "end_turn" and expected_answer in _messages(next_editor, "agent_message_chunk")
            assert len([update for _, update in next_editor.updates if update.session_update == "tool_call"]) == 2
        assert next_editor.buffer_reads == next_editor.permissions == []
        assert not any(update.session_update == "notice" for _, update in next_editor.updates)
        assert buffer.strip() not in repr(editor.updates) + repr(next_editor.updates)
        assert len(final_wire) == 2 and not script.failures
        original, retried = final_wire
        assert {key: value for key, value in original.items() if key != "messages"} == {
            key: value for key, value in retried.items() if key != "messages"
        }
        assert f"patch_file [{edit_done['effectId']}] succeeded" in json.dumps(retried["messages"])

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = find_darwin_recording(turn_id, journal=journal, workspace=str(project), include_interactive=True)
        turn.load()
        assert set(turn.native_effects) == {edit_done["effectId"]}
        receipts = journal.events(str(project), turn.writer.category, turn_id)
        assert [row["body"].get("darwin_editor_idempotent_tool") for row in receipts
                if row["seq"] in (read_start["sequence"], read_done["sequence"])] == [
            {"tool": "read_editor_lines", "call": read_done["callId"], "state": state} for state in ("started", "succeeded")
        ]
        assert turn.attempt_sequences[1] == started["sequence"] and turn.completed["response"] == expected_answer


async def test_acp_darwin_resumes_the_original_unsaved_editor_read(tmp_path):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording

    project = tmp_path / "project"
    project.mkdir()
    target = project / "answer.py"
    target.write_text("DISK_VALUE\n")
    original, changed = "UNSAVED_ORIGINAL", "UNSAVED_AFTER_RESTART"
    marker = tmp_path / "read-committed"
    entry = f"""
import asyncio
from pathlib import Path
from llmcore.agents.cognitive.phases import cycle
from wairu.cli.main import main

act = cycle.act_phase
async def stop_after_read(*args, **kwargs):
    output = await act(*args, **kwargs)
    if kwargs["act_input"].tool_call.name == "read_editor_lines" and output.success:
        Path({str(marker)!r}).touch()
        await asyncio.sleep(120)
    return output

cycle.act_phase = stop_after_read
main()
"""
    fixture = Script()
    decisions = []
    final = "Read the original editor buffer."

    def answer(body):
        text = json.dumps(body["messages"])
        assert changed not in text and "DISK_VALUE" not in text
        if "strategic planning agent" in text:
            decisions.append("plan")
            return "1. Read the editor buffer.\n2. Report the observed value."
        if decisions == ["plan"]:
            assert "read_editor_lines" in {tool["function"]["name"] for tool in body["tools"]}
            decisions.append("read")
            return "buffer", "read_editor_lines", {"path": target.name, "limit": 1}
        assert original in text and "Executed read_editor_lines" in text
        decisions.append("answer")
        return f"Final Answer: {final}"

    class BufferClient(EditorClient):
        def __init__(self, value):
            super().__init__(project)
            self.value = value

        async def read_text_file(self, session_id, path, **kwargs):
            assert path == str(target)
            self.buffer_reads.append(path)
            return {"content": self.value + "\n"}

    fixture.answer = answer
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_read_observation_bytes = 4096\n")
        args = ("--config", str(profile), "acp", "--engine", "darwin")
        launcher = str(Path(sys.executable).with_name("wairu"))

        def launch(client, prefix=(launcher,)):
            return acp.spawn_agent_process(client, *prefix, *args, cwd=project, env=env, use_unstable_protocol=True)

        async def initialize(connection, *, read_buffer=True):
            capabilities = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=read_buffer))
            init = await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=capabilities), 25)
            assert init.agent_capabilities.field_meta["wairu.dev/engine"] == "darwin"

        editor = BufferClient(original)
        async with launch(editor, (sys.executable, "-B", "-c", entry)) as (connection, process):
            await initialize(connection)
            session = await connection.new_session(cwd=str(project), mcp_servers=[])
            work = asyncio.create_task(_prompt(connection, session.session_id, "Read the unsaved editor buffer.", timeout=90))
            try:
                async with asyncio.timeout(45):
                    while not marker.is_file():
                        assert not work.done(), work.exception()
                        await asyncio.sleep(0.05)
                process.kill()
                await process.wait()
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        assert editor.buffer_reads == [str(target)] and not editor.permissions
        assert decisions == ["plan", "read"]

        later = BufferClient(changed)
        async with launch(later) as (connection, _):
            await initialize(connection, read_buffer=False)
            loaded = await connection.load_session(session_id=session.session_id, cwd=str(project), mcp_servers=[])
            status = loaded.field_meta["wairu.dev/darwinRecovery"]
            assert status["pending_read_observation"]["tool"] == "read_editor_lines"
            assert original not in json.dumps(status)
            with pytest.raises(acp.RequestError) as refused:
                await _prompt(connection, session.session_id, "/resume")
            assert "Reconnect with ACP file-read capability" in refused.value.data["message"]
        assert decisions == ["plan", "read"] and later.buffer_reads == []

        async with launch(later) as (connection, _):
            await initialize(connection)
            await connection.load_session(session_id=session.session_id, cwd=str(project), mcp_servers=[])
            reply = await _prompt(connection, session.session_id, "/resume", timeout=60)
        assert reply.stop_reason == "end_turn" and reply.field_meta["wairu.dev/turnId"] == status["turn_id"]
        assert later.buffer_reads == [] and final in _messages(later, "agent_message_chunk")
        assert decisions == ["plan", "read", "answer"] and not fixture.failures
        assert target.read_text() == "DISK_VALUE\n"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = find_darwin_recording(status["turn_id"], journal=journal, workspace=str(project), include_interactive=True)
        turn.load()
        assert turn.opening["editor_reader"] == 1 and turn.completed["response"] == final


@pytest.mark.parametrize("cut", [None, "first.py", "second.py"], ids=["complete", "partial-cut", "full-cut"])
async def test_acp_darwin_recovers_one_reviewed_grouped_patch(tmp_path, cut):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.patch_undo import PatchUndo

    project = tmp_path / "project"
    project.mkdir()
    first, second = project / "first.py", project / "second.py"
    for source in (first, second):
        source.write_text("VALUE = 1\n")
    first.chmod(0o640)
    second.chmod(0o750)
    arguments = {"files": [{
        "path": source.name, "expected_revision": byte_revision(source.read_bytes()),
        "edits": [{"old": "VALUE = 1", "new": "VALUE = 2"}],
    } for source in (first, second)]}
    marker = tmp_path / "patch-installed"
    proposal_count = 0
    feedback = []
    partial = cut == first.name
    final = "The patch stopped after the first file." if partial else "Both reviewed edits are present."
    fixture = Script()

    def answer(body):
        nonlocal proposal_count
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Apply the reviewed patch.\n2. Report which images are present."
        if not proposal_count:
            assert "patch_files" in {item["function"]["name"] for item in body["tools"]}
            proposal_count += 1
            return "grouped-edit", "patch_files", arguments
        feedback.append(messages)
        return f"Final Answer: {final}"

    class PatchClient(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            assert tool_call.title == "patch_files" and tool_call.kind == "edit"
            assert [item.path for item in tool_call.locations] == [str(first), str(second)]
            diff = tool_call.content[0].content.text
            assert diff.count("+VALUE = 2") == 2
            return await super().request_permission(session_id, tool_call, options, **kwargs)

        async def read_text_file(self, session_id, path, **kwargs):
            assert path in (str(first), str(second))
            self.buffer_reads.append(path)
            return {"content": "VALUE = 'unsaved'\n" if self.dirty and path == str(second) else Path(path).read_text()}

    fixture.answer = answer
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        args = ("--config", str(profile), "acp", "--engine", "darwin")
        launcher = str(Path(sys.executable).with_name("wairu"))

        def launch(client, prefix=(launcher,)):
            return acp.spawn_agent_process(client, *prefix, *args, cwd=project, env=env, use_unstable_protocol=True)

        async def initialize(connection):
            caps = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=True))
            init = await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=caps), 25)
            assert init.agent_capabilities.field_meta["wairu.dev/engine"] == "darwin"

        async def reopen(connection):
            await initialize(connection)
            return await connection.load_session(session_id=session.session_id, cwd=str(project), mcp_servers=[])

        dirty = PatchClient(project, dirty=True)
        async with launch(dirty) as (connection, _):
            await initialize(connection)
            session = await connection.new_session(cwd=str(project), mcp_servers=[])
            parked = await _prompt(connection, session.session_id, "Apply both reviewed edits.", timeout=45)
        status = parked.field_meta["wairu.dev/darwinRecovery"]
        assert status["pending_approval"] == {"tool": "patch_files", "decision": "approved"}
        assert "second.py: Editor buffer differs" in _messages(dirty, "agent_message_chunk")
        assert dirty.buffer_reads == [str(first), str(second)] and len(dirty.permissions) == 1
        assert first.read_text() == second.read_text() == "VALUE = 1\n"
        assert not list(project.glob(".wairu-patch-*"))

        editor = PatchClient(project)
        if cut is None:
            async with launch(editor) as (connection, _):
                await reopen(connection)
                result = await _prompt(connection, session.session_id, "/resume", timeout=60)
        else:
            entry = f"""
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins.patch_files import _Target

install = _Target.install
def cut_after_install(self, *args, **kwargs):
    install(self, *args, **kwargs)
    if self.path.name == {cut!r}:
        Path({str(marker)!r}).touch()
        time.sleep(120)

_Target.install = cut_after_install
main()
"""
            async with launch(editor, (sys.executable, "-B", "-c", entry)) as (connection, process):
                await reopen(connection)
                work = asyncio.create_task(_prompt(connection, session.session_id, "/resume", timeout=90))
                try:
                    async with asyncio.timeout(50):
                        while not marker.is_file():
                            assert not work.done(), work.exception()
                            await asyncio.sleep(0.05)
                    process.kill()
                    await process.wait()
                finally:
                    work.cancel()
                    await asyncio.gather(work, return_exceptions=True)
            assert first.read_text() == "VALUE = 2\n"
            assert second.read_text() == ("VALUE = 1\n" if partial else "VALUE = 2\n")
            installed_times = [path.stat().st_mtime_ns for path in (first, second)]
            recovered = PatchClient(project)
            async with launch(recovered) as (connection, _):
                loaded = await reopen(connection)
                assert loaded.field_meta["wairu.dev/darwinRecovery"]["pending_file_observation"]["tool"] == "patch_files"
                result = await _prompt(connection, session.session_id, "/resume", timeout=60)
            assert recovered.permissions == [] and recovered.buffer_reads == []
            assert any("saved_patch_files" in message for message in feedback)
            assert [path.stat().st_mtime_ns for path in (first, second)] == installed_times
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == status["turn_id"]
        assert editor.permissions == [] and editor.buffer_reads == [str(first), str(second)]
        assert proposal_count == 1 and not fixture.failures and any("Executed patch_files" in text for text in feedback)
        assert first.read_text() == "VALUE = 2\n"
        assert second.read_text() == ("VALUE = 1\n" if partial else "VALUE = 2\n")
        assert [stat.S_IMODE(path.stat().st_mode) for path in (first, second)] == [0o640, 0o750]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = find_darwin_recording(status["turn_id"], journal=journal, workspace=str(project), include_interactive=True)
        turn.load()
        assert turn.opening["editor_patch"] == "buffer" and turn.completed["response"] == final
        [effect] = [row for row in turn.native_effects.values() if row["tool"] == "patch_files"]
        assert effect["state"] == ("failed" if partial else "succeeded")
        assert effect["recovered"] == (cut is not None)
        assert PatchUndo(journal, project).latest()[0] == effect["id"]
        assert not list(project.glob(".wairu-patch-*"))


@pytest.mark.parametrize("case", ["manual-group", "versioned-group", "versioned-file", "versioned-conflict"])
async def test_acp_darwin_editor_handoff_preserves_its_exact_offer(tmp_path, case):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording
    from wairu.sessions.patch_undo import PatchUndo

    project = tmp_path / "project"
    project.mkdir()
    grouped = case != "versioned-file"
    manual = case == "manual-group"
    conflict = case == "versioned-conflict"
    target = project / "answer.py"
    sibling = project / "sibling.py"
    paths = (target, sibling) if grouped else (target,)
    for path in paths:
        path.write_text("value = 1\n")
        path.chmod(0o640)
    if grouped:
        tool_name = "patch_files"
        arguments = {"files": [{
            "path": path.name, "expected_revision": byte_revision(path.read_bytes()),
            "edits": [{"old": "value = 1", "new": "value = 2"}],
        } for path in paths]}
    else:
        tool_name = "patch_file"
        arguments = {"path": target.name, "old_string": "value = 1", "new_string": "value = 2"}
    proposal_count = 0
    feedback = []
    final = "The editor reported a conflict." if conflict else "The editor saved the reviewed edit."
    fixture = Script()

    def answer(body):
        nonlocal proposal_count
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Review the proposed edit.\n2. Report the editor outcome."
        if not proposal_count:
            assert tool_name in {item["function"]["name"] for item in body["tools"]}
            proposal_count += 1
            return "editor-change", tool_name, arguments
        feedback.append(messages)
        return f"Final Answer: {final}"

    fixture.answer = answer
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        # Editor acknowledgments must survive even when local file OBSERVE snapshots are disabled.
        profile.write_text(profile.read_text() + "repl_observe_file_edits = false\n")
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(client, *, handoff=False):
            return acp.spawn_agent_process(client, *args, *(("--edit-handoff",) if handoff else ()),
                                           cwd=project, env=env, use_unstable_protocol=True)

        async def initialize(connection, versioned):
            caps = schema.ClientCapabilities(
                fs=schema.FileSystemCapabilities(read_text_file=True),
                field_meta={EDITOR_APPLY_CAPABILITY: 1} if versioned else None,
            )
            init = await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=caps), 25)
            assert init.agent_capabilities.field_meta["wairu.dev/engine"] == "darwin"
            assert init.agent_capabilities.field_meta.get(EDITOR_APPLY_CAPABILITY) == (1 if versioned else None)

        async def reopen(connection, versioned):
            await initialize(connection, versioned)
            return await connection.load_session(session_id=session.session_id, cwd=str(project), mcp_servers=[])

        first = PatchHandoffClient(project, hold_handoff=True) if manual else VersionedEditClient(
            project, hold_apply=conflict, hold_reply=not conflict,
        )
        async with launch(first, handoff=True) as (connection, process):
            await initialize(connection, not manual)
            session = await connection.new_session(cwd=str(project), mcp_servers=[])
            work = asyncio.create_task(_prompt(connection, session.session_id, "Apply the change through the editor.", timeout=90))
            try:
                if conflict:
                    await asyncio.wait_for(first.apply_ready.wait(), 45)
                    first.buffers[str(sibling)] = "value = 'unsaved'\n"
                    first.apply_now.set()
                    answer_reply = await work
                    assert first.buffers[str(sibling)] == "value = 'unsaved'\n"
                else:
                    await asyncio.wait_for((first.handoff_ready if manual else first.applied).wait(), 45)
                    if manual:
                        assert all(path.read_text() == "value = 1\n" for path in paths)
                        target.write_text("value = 2\n")
                    else:
                        assert all(path.read_text() == "value = 2\n" for path in paths)
                    process.kill()
                    await process.wait()
            finally:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        assert len(first.permissions) == 1

        if manual:
            second = PatchHandoffClient(project)
            async with launch(second) as (connection, _):
                loaded = await reopen(connection, False)
                status = loaded.field_meta["wairu.dev/darwinRecovery"]
                assert loaded.field_meta["wairu.dev/editorHandoff"] == "editor_handoff_pending"
                pending = status["pending_editor_handoff"]
                assert pending["mode"] == "manual" and pending["tool"] == tool_name
                parked = await _prompt(connection, session.session_id, "/resume", timeout=60)
                assert parked.field_meta["wairu.dev/darwinRecovery"]["pending_editor_handoff"] == pending
                assert feedback == [] and sibling.read_text() == "value = 1\n"
                sibling.write_text("value = 2\n")
                sibling.chmod(0o600)
                parked = await _prompt(connection, session.session_id, "/resume", timeout=60)
                assert parked.field_meta["wairu.dev/darwinRecovery"]["pending_editor_handoff"] == pending
                assert feedback == [] and sibling.stat().st_mode & 0o777 == 0o600
                sibling.chmod(0o640)
                answer_reply = await _prompt(connection, session.session_id, "/resume", timeout=60)
            original = first.handoffs[0]
            assert len(second.handoffs) == 3 and not second.permissions
            assert all(item.tool_call_id == original.tool_call_id and item.field_meta == original.field_meta
                       for item in second.handoffs)
        elif not conflict:
            incapable = PatchHandoffClient(project)
            async with launch(incapable) as (connection, _):
                loaded = await reopen(connection, False)
                pending = loaded.field_meta["wairu.dev/darwinRecovery"]["pending_editor_handoff"]
                assert pending["mode"] == "versioned"
                parked = await _prompt(connection, session.session_id, "/resume", timeout=60)
                assert parked.field_meta["wairu.dev/darwinRecovery"]["pending_editor_handoff"] == pending
            assert not incapable.handoffs and not incapable.permissions and feedback == []
            second = VersionedEditClient(project, operations=first.operations)
            images = [path.stat().st_mtime_ns for path in paths]
            async with launch(second) as (connection, _):
                await reopen(connection, True)
                answer_reply = await _prompt(connection, session.session_id, "/resume", timeout=60)
            assert first.apply_calls == second.apply_calls and len(second.apply_calls) == 1
            assert second.apply_calls[0]["requestId"] == pending["request_id"]
            assert not second.handoffs and not second.permissions
            assert [path.stat().st_mtime_ns for path in paths] == images

        assert answer_reply.stop_reason == "end_turn"
        if not conflict:
            identifier = first.permissions[0].tool_call_id
            [restored] = [update for _, update in second.updates
                          if update.session_update == "tool_call" and update.tool_call_id == identifier]
            assert restored.status == "pending" and restored.field_meta["wairu.dev/darwinActivity"]["paused"] is True
            [completed] = [update for _, update in second.updates if update.session_update == "tool_call_update"
                           and update.tool_call_id == identifier and update.status == "completed"]
            assert completed.field_meta["wairu.dev/darwinActivity"]["effectId"] == restored.field_meta["wairu.dev/darwinActivity"]["effectId"]
        assert all(path.read_text() == ("value = 1\n" if conflict else "value = 2\n") for path in paths)
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o640 for path in paths)
        assert proposal_count == 1 and not fixture.failures
        assert any(("reported a revision conflict" if conflict else "editor_acknowledged") in item for item in feedback)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        turn = find_darwin_recording(answer_reply.field_meta["wairu.dev/turnId"], journal=journal,
                                     workspace=str(project), include_interactive=True)
        turn.load()
        assert turn.opening["version"] == 9 and turn.completed["response"] == final
        [effect] = [row for row in turn.native_effects.values() if row["tool"] == tool_name]
        assert effect["state"] == ("failed" if conflict else "succeeded")
        assert effect["recovered"] is not conflict
        assert PatchUndo(journal, project).latest() is None


@pytest.mark.parametrize("with_images", (False, True), ids=("embedded-text", "mixed-media"))
async def test_acp_darwin_recovers_exact_attachment_context(tmp_path, with_images):
    from base64 import b64decode

    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import find_darwin_recording

    project = tmp_path / "project"
    project.mkdir()
    target = project / "source file.txt"
    target.write_text("disk version\n")
    caption = "Compare the editor source with the numbered file."
    snapshot = "EDITOR_SNAPSHOT = 'Café'\r\nversion = 1\n"
    final = {"finding": "Recovered the original attachment context."}
    document = {"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]}
    origin = "memory://editor/snapshot"
    blocks = [
        schema.TextContentBlock(text=caption),
        schema.ResourceContentBlock(name="Source", uri=target.as_uri() + "#L2"),
        schema.EmbeddedResourceContentBlock(resource=schema.TextResourceContents(
            uri=origin, mime_type="text/plain", text=snapshot,
        )),
    ]
    expected_images = []
    if with_images:
        gif = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
        blocks.extend([
            schema.ImageContentBlock(data=QUEUED_IMAGE, mime_type="image/png", uri="https://unused.invalid/image"),
            schema.EmbeddedResourceContentBlock(resource=schema.BlobResourceContents(
                uri="memory://editor/clip", blob=gif,
            )),
        ])
        expected_images = [f"data:image/png;base64,{QUEUED_IMAGE}", f"data:image/gif;base64,{gif}"]
    remote_attempt, release = Event(), Event()
    wire = []
    did_read = False
    followup = "Give a fresh text-only reply for the editor."
    fixture = Script()

    def missing_reply():
        remote_attempt.set()
        release.wait(timeout=120)
        return None

    def answer(body):
        nonlocal did_read
        wire.append(body)
        messages = json.dumps(body["messages"], ensure_ascii=False)
        images = [part["image_url"]["url"] for message in body["messages"]
                  if isinstance(message["content"], list)
                  for part in message["content"] if part["type"] == "image_url"]
        if followup in messages:
            assert not images and "EDITOR_SNAPSHOT" not in messages
            if "strategic planning agent" in messages:
                return "1. Answer the new prompt."
            return "Final Answer: The fresh prompt is text only."
        assert images == expected_images
        assert "EDITOR_SNAPSHOT" in messages and "Café" in messages and "source file.txt" in messages
        assert "unused.invalid" not in messages
        if len(wire) == 1:
            return missing_reply
        if "strategic planning agent" in messages:
            return "1. Read the source.\n2. Compare the prepared evidence."
        if not did_read:
            did_read = True
            return "read-source", "read_file_lines", {"path": target.name, "limit": 1}
        return "Final Answer: " + json.dumps(final)

    fixture.answer = answer
    model = "gpt-4.1-mini" if with_images else "gpt-3.5-turbo"
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(
            profile.read_text().replace(replacement.MODEL, model)
            .replace('default_provider="deepseek"', 'default_provider="openai"')
            .replace('[providers.deepseek]', '[providers.openai]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"')
        )
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(client):
            return acp.spawn_agent_process(client, *args, cwd=project, env=env, use_unstable_protocol=True)

        first = EditorClient(project)
        async with launch(first) as (connection, process):
            session_id = await _new(connection, project)
            work = asyncio.create_task(connection.prompt(session_id, blocks, **{"wairu.dev/responseSchema": document}))
            try:
                assert await asyncio.to_thread(remote_attempt.wait, 45), work.exception() if work.done() else None
                process.kill()
                await process.wait()
            finally:
                release.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        assert len(wire) == 1 and not first.buffer_reads
        target.write_text("disk changed during interruption\n")

        resumed = EditorClient(project)
        async with launch(resumed) as (connection, _):
            await _initialize(connection)
            loaded = await connection.load_session(session_id=session_id, cwd=str(project), mcp_servers=[])
            status = loaded.field_meta["wairu.dev/darwinRecovery"]
            turn_id, attempt = status["turn_id"], status["pending_provider_at"]
            assert attempt == 1 and _messages(resumed, "user_message_chunk") == caption
            assert "EDITOR_SNAPSHOT" not in _messages(resumed, "user_message_chunk")
            assert QUEUED_IMAGE not in json.dumps(status)
            with pytest.raises(acp.RequestError) as blocked:
                await _prompt(connection, session_id, "/resume")
            assert "unconfirmed" in blocked.value.data["message"] and len(wire) == 1
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            retry = f"/retry-provider {turn_id} {attempt}"
            if with_images:
                assert status["editor_images"] == {
                    "count": 2, "bytes": sum(len(b64decode(url.partition(",")[2])) for url in expected_images),
                }
                with journal.transaction(write=True) as db:
                    [first_blob] = db.execute(
                        "SELECT data FROM darwin_editor_images WHERE stream=? AND ordinal=0", (turn_id,),
                    ).fetchone()
                    corrupted = first_blob[:-1] + bytes([first_blob[-1] ^ 1])
                    db.execute("UPDATE darwin_editor_images SET data=? WHERE stream=? AND ordinal=0", (corrupted, turn_id))
                with pytest.raises(acp.RequestError) as invalid:
                    await _prompt(connection, session_id, retry)
                assert "image bytes changed" in invalid.value.data["message"] and len(wire) == 1
                with journal.transaction(write=True) as db:
                    db.execute("UPDATE darwin_editor_images SET data=? WHERE stream=? AND ordinal=0", (first_blob, turn_id))
            else:
                assert "editor_images" not in status
            result = await _prompt(connection, session_id, retry, timeout=65)
            fresh = await _prompt(connection, session_id, followup, timeout=45)
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == turn_id
        assert fresh.stop_reason == "end_turn" and fresh.field_meta["wairu.dev/turnId"] != turn_id
        assert "The fresh prompt is text only." in _messages(resumed, "agent_message_chunk")
        assert result.field_meta["wairu.dev/responseValidation"]["status"] == "valid"
        assert not resumed.buffer_reads and wire[0] == wire[1] and did_read and not fixture.failures
        turn = find_darwin_recording(turn_id, journal=journal, workspace=str(project), include_interactive=True)
        turn.load()
        assert turn.opening["display_prompt"] == caption and turn.completed["structured_response"] == final
        assert json.loads(turn.opening["prompt"].rsplit("\n", 1)[1]) == [
            {"kind": "link", "name": "Source", "path": target.name, "fragment": "L2"},
            {"kind": "snapshot", "uri": origin, "text": snapshot, "media_type": "text/plain"},
        ]
        assert QUEUED_IMAGE not in json.dumps(turn.opening)


async def test_acp_darwin_rejects_invalid_attachments_before_admission(tmp_path):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING

    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    (project / "link.txt").symlink_to(outside)
    image = schema.ImageContentBlock(mime_type="image/png", data=QUEUED_IMAGE)
    fixture = Script()
    with replacement.serve(fixture) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(
            profile.read_text().replace(replacement.MODEL, "gpt-3.5-turbo")
            .replace('default_provider="deepseek"', 'default_provider="openai"')
            .replace('[providers.deepseek]', '[providers.openai]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"')
        )
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")
        async with acp.spawn_agent_process(EditorClient(project), *args, cwd=project, env=env,
                                           use_unstable_protocol=True) as (connection, _):
            session_id = await _new(connection, project)
            for blocks, reason in (
                ([image.model_copy(update={"data": "invalid"})], "valid base64"),
                ([image.model_copy(update={"mime_type": "image/jpeg"})], "offered media type"),
                ([image] * 9, "at most 8 images"),
                ([schema.TextContentBlock(text="/resume"), image], "commands separately"),
                ([schema.ResourceContentBlock(name="Outside", uri=(project / "link.txt").as_uri())], "inside this ACP workspace"),
                ([schema.EmbeddedResourceContentBlock(resource=schema.TextResourceContents(
                    uri="memory://editor/large", text="x" * 32768,
                ))], "32 KiB"),
                ([image], "known vision support"),
            ):
                with pytest.raises(acp.RequestError) as rejected:
                    await asyncio.wait_for(connection.prompt(session_id, blocks), 30)
                assert rejected.value.code == -32602 and reason in rejected.value.data["message"]
        assert not fixture.requests
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        assert not journal.streams(str(project), INTERACTIVE_DARWIN_RECORDING)


async def test_acp_companion_prompt_requires_opt_in_and_accepts_bare_resume(workspace):
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, LOCAL_DRAFT)
        origin = _turn(workspace, session_id)
        host = HostService(origin.journal, origin.workspace)
        queued = _queue_companion_prompt(host, origin, FRESH_ATTACHED)
        with pytest.raises(acp.RequestError) as disabled:
            await _prompt(connection, session_id, "resume")
        assert "accept_attached_prompts" in disabled.value.data["message"]
        assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
        with (workspace / "fixture.toml").open("a") as config:
            config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == queued["turn_id"]
        assert result.field_meta["wairu.dev/promptSubmission"]["state"] == "admitted"
    assert _messages(client, "user_message_chunk") == FRESH_ATTACHED
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, FRESH_ATTACHED]


@pytest.mark.parametrize("exact", [False, True], ids=["background-first", "exact-companion-prompt"])
async def test_acp_selects_between_a_companion_prompt_and_background_answer(workspace, exact):
    _background_profile(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("accept_attached_prompts=true\n")
    async with _connection(workspace, EditorClient(workspace)) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, QUESTION_PROMPT)
        origin = _turn(workspace, session_id)
        host, window = _background_window(workspace, origin)
        answer = host.call("question.background.answer", {
            "turn_id": origin.id, "question_id": window["question_id"], "at": window["at"],
            "command_id": uuid4().hex, "answer": _BACKGROUND_REPLY,
        })
        queued = _queue_companion_prompt(host, origin, FRESH_ATTACHED)
        if exact:
            accepted = await _prompt(connection, session_id, f"resume {queued['turn_id']}")
            assert accepted.field_meta["wairu.dev/turnId"] == queued["turn_id"]
            assert _background_window(workspace, origin)[1]["state"] == "queued"
        result = await _prompt(connection, session_id, "resume")
        assert result.field_meta["wairu.dev/turnId"] == answer["followup_turn_id"]
        submission = host.call("turn.submit.status", {"anchor_turn_id": origin.id, "command_id": queued["command_id"]})
    assert submission["state"] == ("admitted" if exact else "superseded")
    assert (workspace / "owner-prompts").exists() == exact
    assert _background_window(workspace, origin)[1]["state"] == "admitted"
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


async def test_acp_companion_steering_moves_to_the_next_native_step(workspace):
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.persona]\ndefault="advice"\n[wairu.personas.advice]\ntool_allow=[]\n'
                     '\n[wairu.protocol]\naccept_attached_prompts=true\n')
    (workspace / "companion-live").touch()
    client = EditorClient(workspace)
    async with _connection(workspace, client) as (connection, _):
        session_id = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session_id, NEXT_PROMPT))
        try:
            await asyncio.wait_for(client.streaming.wait(), timeout=15)
            turn = _turn(workspace, session_id)
            assert turn.attached_steering and turn.provider_attempt["step"] == 0
            host = HostService(turn.journal, turn.workspace)
            command = {"turn_id": turn.id, "command_id": uuid4().hex}
            correction = {**command, "at": turn.tail, "text": FIRST_STEER}
            queued = host.call("turn.steer", correction)
            assert queued["state"] == "queued" and queued["step"] is None
            assert host.call("turn.steer", correction) == queued
        finally:
            (workspace / "live-more").touch()
            (workspace / "live-finish").touch()
        result = await work
        assert result.field_meta["wairu.dev/turnId"] == turn.id
        delivered = host.call("turn.steer.status", command)
        assert delivered["state"] == "delivered" and delivered["step"] == 1
        assert "Applied first correction." in _messages(client, "agent_message_chunk")
        identity = f"{turn.id}/steering/{command['command_id']}"
        messages = [update for _, update in client.updates
                    if update.session_update in ("user_message_chunk", "agent_message_chunk")]
        assert all(update.session_update == "agent_message_chunk" for update in messages[:-1])
        assert (messages[-1].session_update, messages[-1].message_id, messages[-1].content.text) == (
            "user_message_chunk", identity, f"Steer · {FIRST_STEER}",
        )
    cold = EditorClient(workspace)
    async with _connection(workspace, cold) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        assert [(update.message_id, update.content.text) for _, update in cold.updates
                if update.session_update in ("user_message_chunk", "agent_message_chunk")] == [
            (f"{turn.id}/turn.opened", NEXT_PROMPT),
            (identity, f"Steer · {FIRST_STEER}"),
            (f"{turn.id}/turn.closed", "Applied first correction."),
        ]
    assert (workspace / "requests").read_text().splitlines() == ["after archive", FIRST_STEER]
