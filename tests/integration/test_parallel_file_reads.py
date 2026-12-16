"""Exercise bounded native file reads through the real ACP coding host."""

import asyncio
import json
import re
import sys
from pathlib import Path

import pytest

from tests import python_test_entry
from tests.integration.test_acp_recorded import EditorClient, _initialize, _new, _prompt, _turn, acp
from tests.integration.test_process_jobs import until
from tests.integration.test_reviewed_plan import FORGED
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link

READS = ("first", "second", "third", "fourth", "fifth")
ENTRY = python_test_entry("""
import os
from tests.integration.test_parallel_file_reads import install_read_gates
from wairu.cli import app

install_read_gates()
if os.getenv("WAIRU_FIXTURE_LEGACY_FLAT") == "1":
    from wairu.sessions.coding_receipts import CodingReceipts, SEARCH_OUTPUT_READER_VERSION
    from wairu.sessions.tool_dispatch import ToolDispatcher

    initialize = ToolDispatcher.__init__
    add_receipt = CodingReceipts.add

    def legacy_flat(self, *args, **kwargs):
        assert kwargs.get("tool_role") == "off"
        initialize(self, *args, **{**kwargs, "tool_role": "legacy"})

    async def legacy_opening(self, kind, key, **body):
        if kind == "turn.opened" and "output_reader" in body:
            body["output_reader"] = SEARCH_OUTPUT_READER_VERSION
        await add_receipt(self, kind, key, **body)

    ToolDispatcher.__init__ = legacy_flat
    CodingReceipts.add = legacy_opening
app()
""")


def install_read_gates():
    from wairu.plugins.builtin.files import FilesPlugin

    read_page = FilesPlugin._read_line_page

    def gated(self, path, offset, limit, column, expected, budget, stop, tail_lines):
        name = Path(path).stem
        with Path(f"{name}.starts").open("a") as count:
            count.write("read\n")
        if name in READS[:4]:
            while not Path(f"{name}.release").exists():
                if stop.wait(.01):
                    Path(f"{name}.stopped").touch()
                    raise asyncio.CancelledError
        return read_page(self, path, offset, limit, column, expected, budget, stop, tail_lines)

    FilesPlugin._read_line_page = gated


def connect_gated(editor, workspace, command, env, *options):
    return acp.spawn_agent_process(
        editor, sys.executable, "-c", ENTRY, *command[1:], "acp", *options, cwd=workspace, env=env,
        use_unstable_protocol=True,
    )


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize(("action", "mode"), [
    ("recover", "auto"), ("cancel", "auto"), ("recover", "off"), ("recover", "legacy"),
])
async def test_reads_refill_and_persist_before_write_barrier(plan_host, action, mode, request):
    workspace, _, model, transport, command, env = plan_host
    config = Path(command[2])
    original_config = config.read_text()

    def select_tool_role(role):
        config.write_text(original_config.replace("[wairu.protocol]\n", f'[wairu.protocol]\ntool_role="{role}"\n'))

    select_tool_role("off" if mode == "legacy" else mode)
    traces = workspace / "traces"
    traces.mkdir()
    feedback = []

    def release_all():
        for name in READS[:4]:
            (workspace / f"{name}.release").touch()

    request.addfinalizer(release_all)
    for name in READS:
        (workspace / f"{name}.txt").write_text(f"original {name}\n")
    calls = [(name, "read_file_lines", {"path": f"{name}.txt"}) for name in READS]
    calls += [("edit", "patch_file", FORGED), ("verify", "read_file_lines", {"path": "answer.py"})]

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Parallel read fixture"
        query = messages[-1]["content"]
        if mode == "off" and query.startswith("Tool call results in proposal order (JSON):\n"):
            assert not any(message["role"] == "tool" for message in messages)
            rows = json.loads(query.split("\n", 2)[1])
            assert [(row["call_id"], row["tool"], row["arguments"]) for row in rows] == calls
            assert [row["ok"] for row in rows] == [True] * len(READS) + [False, True]
            assert "denied" in rows[-2]["content"].lower()
            feedback.extend(json.loads(row["content"]) for row in [*rows[:-2], rows[-1]])
            return "Read the evidence. The edit was denied."
        if mode == "legacy" and query.startswith("=== read_file_lines executed successfully ==="):
            assert not any(message["role"] == "tool" for message in messages)
            assert "=== patch_file FAILED ===" in query and "denied" in query.lower()
            reads = re.findall(r"=== read_file_lines executed successfully ===\n(.*?)\n=== end of read_file_lines output ===",
                               query, re.DOTALL)
            feedback.extend(map(json.loads, reads))
            return "Read the evidence. The edit was denied."
        if replies := [message for message in messages if message["role"] == "tool"]:
            assert [reply["tool_call_id"] for reply in replies] == [call[0] for call in calls]
            for call_id, tool, _ in calls:
                exchange = transport.native_feedback(messages, call_id)
                assert len(exchange) == 2 and exchange[0] == ("call", tool)
            feedback.extend(json.loads(reply["content"]) for reply in replies)
            return "Updated and verified."
        return calls

    model.answer = answer
    editor = EditorClient(workspace)
    initial_env = {**env, "WAIRU_FIXTURE_LEGACY_FLAT": "1"} if mode == "legacy" else env
    async with connect_gated(editor, workspace, command, initial_env, "--trace-dir=traces") as (connection, process):
        session = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session, "Read five files, then update answer.py and verify."))

        def load_turn():
            return _turn(workspace, session)

        try:
            await asyncio.to_thread(until, lambda: all((workspace / f"{name}.starts").exists() for name in READS[:4]))
            before = await asyncio.to_thread(load_turn)
            assert set(before.effects) == {before.call_key(0, name) for name in READS[:4]}
            assert not before.results and not (workspace / "fifth.starts").exists()
            assert all(effect["proof"] == {"local_read": True} for effect in before.effects.values())

            (workspace / "second.release").touch()
            await asyncio.to_thread(until, lambda: len(load_turn().results) == 2)
            partial = await asyncio.to_thread(load_turn)
            assert set(partial.results) == {partial.call_key(0, name) for name in ("second", "fifth")}
            assert not editor.permissions and not feedback and not (workspace / "answer.starts").exists()
            assert (workspace / "answer.py").read_text() == "value = 1\n"

            if action == "cancel":
                await connection.cancel(session_id=session)
                assert (await work).stop_reason == "cancelled"
                for name in ("first", "third", "fourth"):
                    await asyncio.to_thread(until, (workspace / f"{name}.stopped").exists)
            else:
                process.kill()
                await process.wait()
        finally:
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    if action == "cancel":
        final = await asyncio.to_thread(load_turn)
        assert final.results == partial.results
        assert not editor.permissions and not feedback and (workspace / "answer.py").read_text() == "value = 1\n"
        (trace,) = traces.iterdir()
        report = inspect_trace(trace)
        links = report["effect_links"]
        assert [link["journal_seq"] for link in links] == list(partial.result_sequences.values())
        for link in links:
            detail = inspect_effect_link(final.journal, str(workspace), final.id, link)
            assert detail["tool"] == "read_file_lines" and detail["disposition"] == "Succeeded"
        return

    (workspace / "fifth.txt").write_text("changed after first host exited\n")
    release_all()
    class ReopenedEditor(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            offered = await super().request_permission(session_id, tool_call, options, **kwargs)
            return offered if mode == "auto" else {"outcome": {"outcome": "selected", "optionId": "reject-once"}}

    resumed = ReopenedEditor(workspace)
    async with connect_gated(resumed, workspace, command, env) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        assert (await _prompt(connection, session, "resume")).stop_reason == "end_turn"

    assert [approval.title for approval in resumed.permissions] == ["patch_file"]
    assert [reply["lines"] for reply in feedback[:5]] == [[f"1|original {name}"] for name in READS]
    value = 2 if mode == "auto" else 1
    assert feedback[-1]["lines"] == [f"1|value = {value}"]
    assert (workspace / "answer.py").read_text() == f"value = {value}\n"
    for name in ("second", "fifth"):
        assert (workspace / f"{name}.starts").read_text() == "read\n"
    for name in ("first", "third", "fourth"):
        assert (workspace / f"{name}.starts").read_text() == "read\nread\n"
    final = await asyncio.to_thread(load_turn)
    for key, sequence in partial.effect_sequences.items():
        assert final.effect_sequences[key] == sequence
    for key, sequence in partial.result_sequences.items():
        assert final.result_sequences[key] == sequence
    result_order = sorted(final.result_sequences, key=final.result_sequences.get)
    assert result_order[:2] == [final.call_key(0, name) for name in ("second", "fifth")]
    assert result_order[-2:] == [final.call_key(0, name) for name in ("edit", "verify")]
    if mode != "auto":
        key = final.call_key(0, "edit")
        assert final.approvals[key]["approved"] is False and key not in final.effects
        catalogs = [
            {tool["function"]["name"] for tool in exchange["body"].get("tools") or ()}
            for exchange in model.requests
        ]
        assert any("read_tool_output" in names for names in catalogs) is (mode == "off")


async def test_tool_hooks_keep_builtin_reads_serial(plan_host, request):
    workspace, _, model, transport, command, env = plan_host
    release = workspace / "first.release"
    request.addfinalizer(release.touch)
    (workspace / "first.txt").write_text("first\n")

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Tool hook fixture"
        if transport.native_feedback(messages, "second"):
            return "Read both files."
        return [
            ("first", "read_file_lines", {"path": "first.txt"}),
            ("second", "read_file_lines", {"path": "answer.py"}),
        ]

    model.answer = answer
    async with connect_gated(EditorClient(workspace), workspace, command, env) as (connection, _):
        session = await _new(connection, workspace)
        work = asyncio.create_task(_prompt(connection, session, "Read two files."))
        try:
            await asyncio.to_thread(until, (workspace / "first.starts").exists)
            assert (workspace / "before-tool").exists()
            assert not (workspace / "answer.starts").exists()
            assert not (workspace / "after-tool").exists()
            before = await asyncio.to_thread(_turn, workspace, session)
            assert set(before.effects) == {before.call_key(0, "first")}
            release.touch()
            assert (await work).stop_reason == "end_turn"
        finally:
            release.touch()
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    final = await asyncio.to_thread(_turn, workspace, session)
    assert len(final.results) == 2 and all(effect["proof"] is None for effect in final.effects.values())
    assert final.result_sequences[final.call_key(0, "first")] < final.effect_sequences[final.call_key(0, "second")]


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batched"])
async def test_flat_feedback_reopens_the_shell_output(plan_host, batch):
    workspace, connect, model, transport, command, _ = plan_host
    config = Path(command[2])
    config.write_text(config.read_text().replace(
        "[wairu.protocol]\n", '[wairu.protocol]\ntool_role="off"\n',
    ) + "\n[wairu.plugins.shell]\nmax_output=2400\n")
    marker = "CHECKPOINT NEEDS REPAIR"
    (workspace / "check.py").write_text(
        "with open('check.count', 'a') as count:\n    count.write('run\\n')\n"
        f"print('a' * 30000 + '\\n{marker}\\n' + 'z' * 30000)\nraise SystemExit(7)\n"
    )
    shell = ("check", "run_command", {"command": "python check.py"})
    recovered = []

    def answer(body):
        messages = body["messages"]
        names = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if transport.TITLE in json.dumps(messages) and not names:
            return "Retained shell output fixture"
        assert not any(message["role"] == "tool" for message in messages)
        query = messages[-1]["content"]
        if query == prompt:
            return [shell, ("read", "read_file_lines", {"path": "answer.py"})] if batch else shell
        if "match_start" in query:
            rows = json.loads(query.split("\n", 2)[1])
            assert [(row["call_id"], row["ok"]) for row in rows] == [("recover", True), ("foreign", False)]
            page = json.loads(rows[0]["content"])
            assert (page["match_start"], page["match_end"]) == (30001, 30001 + len(marker))
            assert marker in page["data"] and len(page["data"]) == 128
            assert "Tool read_tool_output failed while executing." in rows[1]["content"]
            recovered.append(page["artifact_id"])
            return "I found the checkpoint diagnostic in the retained log."
        assert "read_tool_output" in names
        if batch:
            rows = json.loads(query.split("\n", 2)[1])
            assert [row["call_id"] for row in rows] == ["check", "read"]
            assert not rows[0]["ok"] and rows[1]["ok"]
            assert "Use read_tool_output" not in rows[1]["content"]
            feedback = rows[0]["content"]
        else:
            feedback = query
        assert "Exit code: 7" in feedback and marker not in feedback and len(feedback) < 3500
        artifact_id = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", feedback)[1]
        return [
            ("recover", "read_tool_output", {"artifact_id": artifact_id, "find": marker, "limit": 128}),
            ("foreign", "read_tool_output", {"artifact_id": "0" * 32, "limit": 128}),
        ]

    prompt = "Run the check and recover the diagnostic from the middle of its retained output."
    model.answer = answer
    editor = EditorClient(workspace)
    async with connect(editor) as (connection, _):
        session = await _new(connection, workspace)
        assert (await _prompt(connection, session, prompt, timeout=60)).stop_reason == "end_turn"

    turn = await asyncio.to_thread(_turn, workspace, session)
    assert recovered == [turn.results[turn.call_key(0, "check")]["result"]["output_artifacts"]["stdout"]["artifact_id"]]
    foreign = turn.results[turn.call_key(1, "foreign")]["result"]
    assert not foreign["success"] and foreign["result"] is None
    assert [permission.title for permission in editor.permissions] == ["run_command"]
    assert (workspace / "check.count").read_text() == "run\n"
