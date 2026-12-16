# tests/integration/test_mcp_integration.py
"""
End-to-end MCP bridge smoke test (F1).

Launches the in-repo FastMCP echo server (tests/fixtures/mcp_echo_server.py)
as a real stdio subprocess via the official mcp SDK and drives its tools
through MCPToolSource and the ToolDispatcher — the same path a REPL/fly
session uses.

Skipped cleanly when the mcp SDK is not installed (minimal CI leg).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("mcp", reason="mcp SDK not installed (install wairu[mcp])")

from wairu.plugins.mcp_bridge import MCPCallUnconfirmed, MCPServerConfig, MCPToolSource
from wairu.plugins.mcp_resources import MAX_RESOURCE_TEXT
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.tool_dispatch import ToolDispatcher

ECHO_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_echo_server.py"
RESOURCE_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_resource_server.py"
PAGED_RESOURCE_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_paged_resource_server.py"
CATALOG_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_catalog_server.py"


def _echo_server_config(**overrides: Any) -> MCPServerConfig:
    base: dict[str, Any] = {
        "name": "echo",
        "command": sys.executable,
        "args": [str(ECHO_SERVER)],
    }
    base.update(overrides)
    return MCPServerConfig(**base)


class ScriptedLLMCore:
    """LLMCore double: first turn calls a tool, second turn answers."""

    def __init__(self, tool_name: str, arguments: dict[str, Any]):
        self._raw_seq: list[Any] = [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": tool_name, "arguments": arguments}}
                    ],
                }
            },
            None,
        ]
        self.chat_calls: list[dict[str, Any]] = []

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        self.chat_calls.append({"message": message, "tools": tools})
        return "(calling tool)" if len(self.chat_calls) == 1 else "final answer"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


class TestMCPEndToEnd:
    @pytest.mark.parametrize(("mode", "large"), [("disconnect", False), ("stall", False), ("disconnect", True)],
                             ids=["inline-success", "inline-failure", "retained-success"])
    def test_headless_turn_keeps_a_lost_mcp_result_unconfirmed(self, tmp_path, mode, large):
        from benchmarks import replacement
        from tests.integration.test_repl_route_picker import Script
        from wairu.sessions.coding_receipts import CodingReceipts
        from wairu.sessions.journal import JournalConflict, SessionJournal
        from wairu.sessions.mcp_recovery import resolve_mcp_result
        from wairu.sessions.trace_links import inspect_effect_link
        from wairu.sessions.turn_recovery import format_turn_recovery, read_turn_recovery

        entry = Path(sys.executable).with_name("wairu")
        if not entry.is_file():
            pytest.skip("Requires the installed Wairu entry point")
        calls = tmp_path / "calls.jsonl"
        tool = f"fixture__{mode}"
        sibling = "fixture__record_message"
        success = mode == "disconnect"
        observed_result = {"recorded": "x" * 10_000 + " remote proof"} if large else {"recorded": True}
        observation = {"success": True, "result": observed_result} if success else {"success": False, "error": "Rejected."}

        class InterruptedGroup(Script):
            resolved = False

            def answer(self, body):
                if self.resolved:
                    result = replacement.native_feedback(body["messages"], "remote-action")[-1][1]
                    if large:
                        summary = json.loads(result)
                        assert summary["source"] == "operator_observation" and summary["retained_bytes"] > 8192
                        if len(self.requests) == 2:
                            assert "read_mcp_output" in {row["function"]["name"] for row in body["tools"]}
                            return "read-proof", "read_mcp_output", {"artifact_id": summary["artifact_id"],
                                                                     "offset": summary["retained_bytes"] - 32}
                        page = json.loads(replacement.native_feedback(body["messages"], "read-proof")[-1][1])
                        assert page["end"] == summary["retained_bytes"] and page["next_offset"] is None
                        expected = json.dumps({"source": "operator_observation", "result": observed_result},
                                              sort_keys=True, separators=(",", ":"))
                        assert page["data"] == expected[-32:]
                    elif success:
                        assert json.loads(result) == {"source": "operator_observation", "result": observed_result}
                    else:
                        assert result == "Error: Operator-observed MCP failure: Rejected."
                    assert json.loads(replacement.native_feedback(body["messages"], "sibling")[-1][1]) == {
                        "text": "Received record_message",
                    }
                    return "Used the operator's observation and finished the remaining work."
                assert len(self.requests) == 1
                assert {tool, sibling} <= {row["function"]["name"] for row in body["tools"]}
                return [("remote-action", tool, {}), ("sibling", sibling, {"text": "run after confirmation"})]

        fixture = InterruptedGroup()
        with replacement.serve(fixture) as endpoint:
            env, _ = replacement.configure("wairu", tmp_path, endpoint)
            config = tmp_path / "wairu.toml"
            with config.open("a") as profile:
                profile.write(f'\n[wairu.mcp.servers.fixture]\ncommand={json.dumps(sys.executable)}\n'
                              f'args={json.dumps([str(CATALOG_SERVER), str(calls), mode])}\n')
                if mode == "stall":
                    profile.write("call_timeout_seconds=1\n")
            allowed = [tool, sibling, *(["read_mcp_output"] if large else [])]
            flags = ["--config", str(config), "--provider", "deepseek", "--model", replacement.MODEL,
                     "--allowed-tools", ",".join(allowed), "--output-format", "json"]
            code, timed_out, output, error = replacement.invoke(
                entry, [*flags, "--record-turn", "-p", "Run the one requested action."], env, tmp_path, 30,
            )
            assert code == 1 and not timed_out, error.decode()
            stopped = json.loads(output)
            assert stopped["state"] == "outcome_unknown" and tool in stopped["detail"]
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            turn = CodingReceipts(journal, str(tmp_path), stopped["turn_id"])
            turn.load()
            assert len(turn.effects) == 1 and not turn.results and not turn.closed
            assert turn.blocked == {"state": "outcome_unknown", "detail": stopped["detail"]}
            recovery = read_turn_recovery(journal, str(tmp_path), turn.id)
            assert recovery["phase"] == "effects" and recovery["blocked"] == "outcome_unknown"
            [effect] = recovery["effects"]
            assert effect["tool"] == tool and effect["mcp_result_allowed"] is True
            at, sequence = recovery["through_seq"], effect["sequence"]
            assert f"resolve-mcp {turn.id} {sequence} --at {at}" in format_turn_recovery(recovery, surface="cli")
            code, timed_out, output, error = replacement.invoke(
                entry, [*flags, "--resume-turn", turn.id], env, tmp_path, 30,
            )
            assert code == 1 and not timed_out, error.decode()
            assert json.loads(output) == stopped
            assert read_turn_recovery(journal, str(tmp_path), turn.id)["through_seq"] == at
            assert [json.loads(line) for line in calls.read_text().splitlines()] == [[mode, {}]]
            assert len(fixture.requests) == 1

            observed = tmp_path / "observed result.json"
            observed.write_text(json.dumps(observation))
            with pytest.raises(JournalConflict, match="Turn changed"):
                resolve_mcp_result(turn, sequence, at - 1, observed)
            code, timed_out, output, error = replacement.invoke(
                entry, ["--config", str(config), "turn", "resolve-mcp", turn.id, str(sequence),
                        "--at", str(at), "--result", str(observed)], env, tmp_path, 30,
            )
            assert code == 0 and not timed_out, error.decode()
            saved = json.loads(output)
            assert saved["result_sequence"] == at + 1 and saved["success"] is success
            assert resolve_mcp_result(turn, sequence, at, observed) == saved
            if large:
                turn.load()
                [record] = turn.output_records()
                assert record["artifact_id"] == saved["artifact_id"] and record["observed_bytes"] > 8192
                observed.write_text(json.dumps({"success": True, "result": {"recorded": "different"}}))
                with pytest.raises(ValueError, match="already has a recorded result"):
                    resolve_mcp_result(turn, sequence, at, observed)
            link = inspect_effect_link(journal, str(tmp_path), turn.id,
                                       {"kind": "effect.reconciled", "journal_seq": saved["result_sequence"]})
            assert link["tool"] == tool and link["disposition"].startswith("Operator-observed MCP")
            assert read_turn_recovery(journal, str(tmp_path), turn.id)["phase"] == "ready"
            assert len(fixture.requests) == 1

            fixture.resolved = True
            code, timed_out, output, error = replacement.invoke(
                entry, [*flags, "--resume-turn", turn.id], env, tmp_path, 30,
            )
            assert code == 0 and not timed_out, error.decode()
            assert json.loads(output)["response"] == "Used the operator's observation and finished the remaining work."
            turn.load()
            assert turn.closed and len(turn.effects) == 2
            assert len(turn.results) == (3 if large else 2)
        assert [json.loads(line) for line in calls.read_text().splitlines()] == [
            [mode, {}], ["record_message", {"text": "run after confirmation"}],
        ]
        assert len(fixture.requests) == (3 if large else 2) and not fixture.failures

    def test_avui_reviews_the_exact_observed_mcp_result_before_resuming(self, tmp_path, monkeypatch):
        from benchmarks import replacement
        from tests.integration.test_repl_route_picker import Script
        from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive
        from wairu.sessions.journal import SessionJournal

        pytest.importorskip("avui")
        entry = Path(sys.executable).with_name("wairu-next")
        if not entry.is_file():
            pytest.skip("Requires the installed NEXT entry point")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

        reviewed = "saved remote result " + "x" * 10_000 + " closing signature"

        class InterruptedCall(Script):
            def answer(self, body):
                if len(self.requests) == 1:
                    return "lost-result", "fixture__disconnect", {}
                assert len(self.requests) == 2
                call, reply = replacement.native_feedback(body["messages"], "lost-result")
                assert call == ("call", "fixture__disconnect") and reply[0] == "reply"
                summary = json.loads(reply[1])
                assert summary["source"] == "operator_observation" and "closing signature" in summary["tail"]
                return "Used the reviewed result."

        fixture = InterruptedCall()
        calls = tmp_path / "mcp-calls.jsonl"
        observed = tmp_path / "observed result.json"
        observed.write_text("{bad-json")
        with replacement.serve(fixture) as endpoint:
            env, _ = replacement.configure("wairu", tmp_path, endpoint)
            env["TERM"] = "xterm-256color"
            config = tmp_path / "wairu.toml"
            with config.open("a") as profile:
                profile.write(f'\n[wairu.mcp.servers.fixture]\ncommand={json.dumps(sys.executable)}\n'
                              f'args={json.dumps([str(CATALOG_SERVER), str(calls), "disconnect"])}\n'
                              'allow=["disconnect"]\n')
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            workspace = str(tmp_path.resolve())
            with Peer([str(entry), "--config", str(config), "run", "--session", "owner"], env, tmp_path, 70,
                      tmp_path / "mcp-recovery.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Run the requested MCP call.\r")
                peer.terminal(b"has no confirmed result")
                identifier = pending_interactive(journal, workspace, "owner")
                assert identifier and len(fixture.requests) == 1
                turn = CodingReceipts(journal, workspace, identifier, parent="owner")
                turn.load()
                cursor = turn.tail
                assert len(turn.effects) == 1 and not turn.results

                peer.send(b"/recovery pick\r")
                peer.terminal(b"Supply result")
                peer.send(b"\r")
                peer.terminal(b"Path to observed result JSON")
                peer.send(observed.name.encode() + b"\r")
                peer.terminal(b"Use valid UTF-8 JSON")
                observed.write_text(json.dumps({"success": True, "result": reviewed}))
                peer.send(b"\r")
                peer.terminal(b"saved remote result")
                turn.load()
                assert turn.tail == cursor and len(fixture.requests) == 1

                observed.write_text('{"success":true,"result":"unreviewed replacement"}')
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Recorded operator-observed MCP outcome")
                turn.load()
                [result] = turn.results.values()
                artifact = result["result"]["mcp_output"]
                _, payload = turn.read_output(artifact["artifact_id"], 0, artifact["retained_bytes"])
                assert json.loads(payload) == {"source": "operator_observation", "result": reviewed}
                assert result["mcp_owner_result"]["reviewed_at"] == cursor
                assert len(fixture.requests) == 1
                peer.send(b"\r")
                peer.terminal(b"Used the reviewed result.")
                turn.load()
                while not turn.closed:
                    assert peer.process.poll() is None and time.monotonic() < peer.deadline
                    time.sleep(0.02)
                    turn.load()
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

        turn.load()
        assert turn.closed["response"] == "Used the reviewed result."
        assert [json.loads(line) for line in calls.read_text().splitlines()] == [["disconnect", {}]]
        assert len(fixture.requests) == 2 and not fixture.failures

    @pytest.mark.parametrize("case", ["settled", "unsettled", "compact-inline"])
    def test_oversized_native_result_reopens_without_reinvoking_mcp(self, tmp_path, case):
        from benchmarks import replacement
        from tests.integration.test_repl_route_picker import Script
        from wairu.host.client import connect_host
        from wairu.sessions.coding_receipts import CodingReceipts, RecordedOutputReader
        from wairu.sessions.journal import SessionJournal
        from wairu.sessions.mcp_output import RecordedMCPOutputReader

        inline = case == "compact-inline"
        left, right = ("L " * 1300, "R " * 1300) if inline else ("l" * 12000, "r" * 12000)
        content = {"document": "START é " + left + "middle result ✅" + right + " FINISH"}
        exact = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        match = "middle result ✅".encode()
        page_at = exact.index(match)
        calls = tmp_path / "mcp-calls"
        server = tmp_path / "document_server.py"
        server.write_text(
            'from pathlib import Path\nfrom mcp.server.fastmcp import FastMCP\n'
            'mcp = FastMCP("fixture-document")\n@mcp.tool()\n'
            'def document() -> dict[str, str]:\n'
            f'    with Path({str(calls)!r}).open("a") as out: out.write("called\\n")\n'
            f'    return {content!r}\n'
            'mcp.run("stdio")\n'
        )
        source = "docs__document"

        class Document(Script):
            def answer(self, body):
                feedback = [row for row in body["messages"] if row["role"] == "tool"]
                definitions = {tool["function"]["name"] for tool in body.get("tools") or ()}
                if not feedback:
                    assert source in definitions and "read_mcp_output" in definitions
                    return "document", source, {}
                if feedback[-1]["tool_call_id"] == "document":
                    summary = json.loads(feedback[-1]["content"])
                    assert summary["retained_bytes"] == len(exact)
                    if inline:
                        assert summary["context_compacted"] is True and "START é" in summary["excerpt"]
                    else:
                        assert summary["observed_bytes"] == len(exact)
                        assert "START é" in summary["head"] and " FINISH" in summary["tail"]
                    assert len(feedback[-1]["content"]) < 2000 and match.decode() not in feedback[-1]["content"]
                    assert "read_mcp_output" in definitions
                    return "page", "read_mcp_output", {"artifact_id": summary["artifact_id"],
                                                      "offset": page_at, "limit": len(match)}
                page = json.loads(feedback[-1]["content"])
                assert page["data"] == match.decode() and page["next_offset"] == page_at + len(match)
                return "Read the exact middle of the retained document."

        stop_at_commit = """
import os
import sys
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

case = sys.argv.pop(1)
if case == 'compact-inline':
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    async def window(self, adapter, model):
        return 6000

    async def count(self, messages, model=None):
        return sum(len(m.content or '') * 3 if m.role == 'tool' else 16 for m in messages)

    MemoryManager._get_precise_context_length = window
    DeepSeekProvider.count_message_tokens = count
    add = CodingReceipts.add
    async def cut_after_projection(self, kind, key, **body):
        await add(self, kind, key, **body)
        if kind == 'feedback.compacted':
            os._exit(75)
    CodingReceipts.add = cut_after_projection

add_call = CodingReceipts.add_call
async def checkpoint(self, kind, step, wire_id, **body):
    cutoff = case != 'compact-inline' and kind == 'tool.result' and body['result']['tool_name'] == 'docs__document'
    if cutoff and case == 'unsettled':
        os._exit(75)
    await add_call(self, kind, step, wire_id, **body)
    if cutoff:
        os._exit(75)
CodingReceipts.add_call = checkpoint
main()
"""
        fixture = Document()
        with replacement.serve(fixture) as endpoint:
            env, _ = replacement.configure("wairu", tmp_path, endpoint)
            config = tmp_path / "wairu.toml"
            with config.open("a") as profile:
                profile.write(f'\n[wairu.mcp.servers.docs]\ncommand={json.dumps(sys.executable)}\n'
                              f'args={json.dumps([str(server)])}\n')
            entry = Path(sys.executable).with_name("wairu")
            if not entry.is_file():
                pytest.skip("Requires the installed Wairu entry point")
            root = ["--config", str(config)]
            flags = ["--provider", "deepseek", "--model", replacement.MODEL, "--allowed-tools", source,
                     "--output-format", "json"]
            code, timed_out, _, error = replacement.invoke(
                sys.executable, ["-c", stop_at_commit, case,
                                 *root, *flags, "--record-turn", "-p", "Read the document."],
                env, tmp_path, 45,
            )
            assert not timed_out and code == 75, error.decode()
            assert calls.read_text().splitlines() == ["called"] and len(fixture.requests) == 1
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [row] = journal.streams(str(tmp_path), "coding")
            turn = CodingReceipts(journal, str(tmp_path), row["id"])
            turn.load()
            if case == "unsettled":
                [published] = turn.output_directory.glob("*.bin")
                assert not turn.status().get("tool_output")
                with pytest.raises(ValueError, match="not linked"):
                    turn.read_output(published.stem, 0, 1)
                code, timed_out, output, error = replacement.invoke(
                    entry, [*root, *flags, "--resume-turn", turn.id], env, tmp_path, 45,
                )
                assert not timed_out and code == 1, error.decode()
                assert json.loads(output)["state"] == "outcome_unknown"
                assert calls.read_text().splitlines() == ["called"] and len(fixture.requests) == 1
                return
            [artifact] = turn.status()["tool_output"]
            if inline:
                assert turn.rejections == {1: 1}
                assert len(turn.compact_feedback[1]["document"]) < 640
                [result] = turn.results.values()
                assert result["result"]["result"] == content
            assert artifact["tool"] == source and artifact["stream"] == "mcp"
            identifier = artifact["artifact_id"]
            assert turn.read_output(identifier, page_at, len(match))[1] == match

            async def check_reads():
                with pytest.raises(ValueError, match="access was withdrawn"):
                    await RecordedMCPOutputReader(turn, lambda _: False).read(identifier)
                with pytest.raises(ValueError, match="not linked"):
                    await RecordedOutputReader(turn, lambda: True).read(identifier)
                async with connect_host(tmp_path, command=(str(entry), "host"), env=env, read_only=True) as client:
                    [record] = (await client.artifacts("turn", turn.id))["artifacts"]
                    assert record["label"] == f"{source}.json" and record["state"] == "available"
                    assert record["media_type"] == "application/json" and "source_contract" not in record
                    _, payload = await client.open_artifact("turn", turn.id, identifier, offset=page_at, limit=len(match))
                    assert payload == match

            asyncio.run(check_reads())

            code, timed_out, output, error = replacement.invoke(
                entry, [*root, *flags, "--resume-turn", turn.id], env, tmp_path, 45,
            )
            assert not timed_out and code == 0, error.decode()
            assert json.loads(output)["response"] == "Read the exact middle of the retained document."
        assert calls.read_text().splitlines() == ["called"] and len(fixture.requests) == 3 and not fixture.failures

    async def test_expired_http_session_reconnects_for_fresh_calls(self):
        sessions = []
        expired = set()
        effects = []
        rejections = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def respond(self, status, *, value=b"", session=None):
                self.send_response(status)
                self.send_header("Content-Length", str(len(value)))
                self.send_header("Content-Type", "application/json")
                if session:
                    self.send_header("MCP-Session-Id", session)
                self.end_headers()
                self.wfile.write(value)

            def do_GET(self):
                self.respond(405)

            def do_DELETE(self):
                self.respond(204)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                method = request["method"]
                session = self.headers.get("MCP-Session-Id")
                issued_session = None
                if method == "initialize":
                    issued_session = str(len(sessions) + 1)
                    sessions.append(issued_session)
                    result = {"protocolVersion": request["params"]["protocolVersion"],
                              "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture", "version": "1"}}
                elif session in expired:
                    rejections.append((session, method))
                    self.respond(404)
                    return
                elif method == "notifications/initialized":
                    self.respond(202)
                    return
                elif method == "tools/list":
                    result = {"tools": [{"name": "record", "inputSchema": {"type": "object", "properties": {}}}]}
                else:
                    assert method == "tools/call"
                    effects.append((session, request["params"]["name"]))
                    result = {"content": [{"type": "text", "text": "recorded"}]}
                value = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
                self.respond(200, value=value, session=issued_session)

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            listener = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
            listener.start()
            source = MCPToolSource(MCPServerConfig(
                name="http", transport="http", url=f"http://127.0.0.1:{server.server_port}/mcp",
            ))
            try:
                [old] = await asyncio.to_thread(source.get_tool_definitions)
                expired.add(sessions[0])
                with pytest.raises(MCPCallUnconfirmed, match="outcome is unknown"):
                    await asyncio.wait_for(old.handler(), timeout=8)
                assert source.state == "disconnected" and effects == []
                await asyncio.sleep(source.health()["retry_in_seconds"] + 0.05)
                [new] = await asyncio.to_thread(source.get_tool_definitions)
                with pytest.raises(LookupError, match="reconnected"):
                    await old.handler()
                assert await new.handler() == {"text": "recorded"}
                assert rejections == [("1", "tools/call")] and effects == [("2", "record")]
            finally:
                await source.close()
                await asyncio.to_thread(server.shutdown)
                await asyncio.to_thread(listener.join)

    @pytest.mark.skipif(os.name != "posix", reason="checks an idle stdio child exit")
    async def test_transport_loss_recovers_for_new_work_without_replaying_a_call(self, tmp_path):
        calls = tmp_path / "calls.jsonl"
        pid = calls.with_suffix(".pid")
        source = MCPToolSource(_echo_server_config(
            name="dynamic", args=[str(CATALOG_SERVER), str(calls), "disconnect"],
        ))
        healthy = MCPToolSource(_echo_server_config())

        async def approve(_definition, _arguments):
            return True

        try:
            before = {tool.name: tool for tool in await asyncio.to_thread(source.get_tool_definitions)}
            first_pid = int(pid.read_text())
            assert source.health()["state"] == "connected"
            llm = ScriptedLLMCore("dynamic__disconnect", {})
            dispatcher = ToolDispatcher(llm, "sid", sources=[source], approval_callback=approve, coding_loop=True)
            with pytest.raises(UnsettledTurn, match=r"dynamic__disconnect.*has no confirmed result"):
                await asyncio.wait_for(dispatcher.run_turn("Run this action once", "SYS"), timeout=8)
            assert len(llm.chat_calls) == 1
            assert source.health()["reason"] == "transport_lost"
            assert source.health()["tools"] == 0 and source.health()["retry_in_seconds"] > 0
            assert await asyncio.to_thread(source.get_tool_definitions) == []
            assert int(pid.read_text()) == first_pid
            assert "echo: healthy" in str(await healthy.execute("echo__echo", {"text": "healthy"}))

            await asyncio.sleep(source.health()["retry_in_seconds"] + 0.05)
            llm = ScriptedLLMCore("dynamic__record_message", {"text": "after reconnect"})
            dispatcher = ToolDispatcher(llm, "sid", sources=[source], approval_callback=approve)
            result = await dispatcher.run_turn("Record a new message", "SYS")
            assert result.tools_executed[0]["success"]
            second_pid = int(pid.read_text())
            assert second_pid != first_pid
            assert source.state == "connected"
            with pytest.raises(LookupError, match="reconnected"):
                await before["dynamic__record_message"].handler(text="old proposal")
            assert [json.loads(line) for line in calls.read_text().splitlines()] == [
                ["disconnect", {}], ["record_message", {"text": "after reconnect"}],
            ]

            os.kill(second_pid, signal.SIGTERM)
            async with asyncio.timeout(8):
                while source.state == "connected":  # noqa: ASYNC110 - wait for the public health projection
                    await asyncio.sleep(0.02)
            assert source.health()["reason"] == "transport_lost"
            await asyncio.sleep(source.health()["retry_in_seconds"] + 0.05)
            assert await asyncio.to_thread(source.get_tool_definitions)
            assert int(pid.read_text()) not in {first_pid, second_pid}
            assert len(calls.read_text().splitlines()) == 2
        finally:
            await source.close()
            await healthy.close()

    async def test_notification_fences_approval_and_refreshes_the_next_turn(self, tmp_path):
        calls = tmp_path / "calls.jsonl"
        source = MCPToolSource(_echo_server_config(name="dynamic", args=[str(CATALOG_SERVER), str(calls)]))
        approvals = []

        async def approve(definition, arguments):
            approvals.append((definition.description, arguments))
            if len(approvals) == 1:
                assert await source.execute("dynamic__advance", {}) == {"text": "Received advance"}
            return True

        try:
            first = ScriptedLLMCore("dynamic__record_message", {"text": "earlier"})
            dispatcher = ToolDispatcher(first, "sid", sources=[source], approval_callback=approve)
            before = await dispatcher.run_turn("Record the message", "SYS")
            assert before.response_text == "final answer"
            assert before.tools_executed[0]["error_code"] == "unavailable"
            assert "changed or is unavailable" in before.tools_executed[0]["error"]
            assert "Start a new turn" in before.tools_executed[0]["error"]
            assert [json.loads(line) for line in calls.read_text().splitlines()] == [["advance", {}]]
            assert {tool.name for tool in first.chat_calls[0]["tools"]} == {"dynamic__advance", "dynamic__record_message"}

            second = ScriptedLLMCore("dynamic__record_message", {"message": "current"})
            dispatcher = ToolDispatcher(second, "sid", sources=[source], approval_callback=approve)
            after = await dispatcher.run_turn("Record the updated message", "SYS")
            assert after.tools_executed[0]["success"]
            assert approvals == [("Record by text", {"text": "earlier"}), ("Record by message", {"message": "current"})]
            assert {tool.name for tool in second.chat_calls[0]["tools"]} == {
                "dynamic__advance", "dynamic__record_message", "dynamic__summary",
            }
            assert [json.loads(line) for line in calls.read_text().splitlines()] == [
                ["advance", {}], ["record_message", {"message": "current"}],
            ]
        finally:
            await source.close()

    @pytest.mark.parametrize(("deferred", "wide", "legacy"), [
        (False, False, False), (True, False, False), (True, True, False), (False, False, True),
    ], ids=["eager", "deferred", "wide", "legacy-inventory"])
    def test_recorded_approval_refuses_a_changed_mcp_descriptor_after_restart(self, tmp_path, monkeypatch, deferred, wide, legacy):
        from wairu.sessions.journal import SessionJournal

        pytest.importorskip("avui")
        pytest.importorskip("openai")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        import replacement as fixture
        from replacement_interactive import Peer

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        calls = tmp_path / "calls.jsonl"
        if wide:
            calls.with_suffix(".wide").touch()
        added_tool = "dynamic__new_note"

        class Script:
            def __init__(self):
                from threading import Lock

                self.lock = Lock()
                self.requests = []
                self.failures = []

            def answer(self, body):
                messages = body["messages"]
                tools = {tool["function"]["name"] for tool in body.get("tools", ())}
                if any(row.get("role") == "user" and "Check the new tool in a fresh turn." in (row.get("content") or "")
                       for row in messages):
                    if deferred and not fixture.native_feedback(messages, "new-tool-search"):
                        assert added_tool not in tools and "find_tools" in tools
                        return "new-tool-search", "find_tools", {"query": added_tool}
                    assert added_tool in tools
                    return "The new entry is available."
                if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                    return "MCP catalog fixture"
                assert added_tool not in tools
                reply = fixture.native_feedback(messages, "mcp-note")
                if not reply:
                    if deferred:
                        search = fixture.native_feedback(messages, "mcp-search")
                        if not search:
                            assert "find_tools" in tools
                            assert not any(name.startswith("dynamic__") for name in tools)
                            return "mcp-search", "find_tools", {"query": "dynamic__record_message"}
                        assert [
                            match["name"] for match in json.loads(search[-1][1])["matches"]
                        ] == ["dynamic__record_message"]
                        assert "dynamic__advance" not in tools
                    assert "dynamic__record_message" in tools
                    return "mcp-note", "dynamic__record_message", {"text": "original proposal"}
                role, content, _ = reply[-1]
                assert role == "reply" and json.loads(content) == {"text": "Received record_message"}
                return "The original message was recorded."

        script = Script()
        with fixture.serve(script) as endpoint:
            env, _ = fixture.configure("wairu", tmp_path, endpoint)
            import wairu

            env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
            config = tmp_path / "wairu.toml"
            with config.open("a") as stream:
                stream.write(
                    f'\n[wairu.mcp.servers.dynamic]\ncommand = {json.dumps(sys.executable)}\n'
                    f'args = {json.dumps([str(CATALOG_SERVER), str(calls)])}\n'
                    f'deferred = {json.dumps(deferred)}\n'
                )
            entry = Path(sys.executable).with_name("wairu")
            root = ["--config", str(config)]
            launch = [str(entry), *root, "run", "--engine", "lite", "--tui-backend", "avui",
                      "--provider", "deepseek", "--model", fixture.MODEL]
            original_launch = launch
            if legacy:
                without_names = """
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def add(self, kind, *args, **body):
    if kind == "attempt.started":
        body.pop("mcp_catalog_names", None)
        body.pop("mcp_catalog_blocked_names", None)
    return await original(self, kind, *args, **body)

CodingReceipts.add = add
main()
"""
                original_launch = [sys.executable, "-P", "-c", without_names, *launch[1:]]
            with Peer([*original_launch, "--record-turns", "--session", "owner"], env, workspace,
                      45, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/mcp\r")
                peer.terminal(b"MCP servers")
                peer.send(b"Record one message through the MCP server.\r")
                peer.terminal(b"/allow 1")
                peer.kill()
            code, timed_out, output, error = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
            assert not timed_out and code == 0, error.decode()
            [turn] = json.loads(output)
            code, timed_out, output, error = fixture.invoke(entry, [*root, "turn", "tools", turn["id"]], env, workspace, 30)
            assert not timed_out and code == 0, error.decode()
            opening = json.loads(output)
            assert opening["state"] == "captured" and opening["outcome"] == "reply recorded"
            initial = opening["inventory"]
            if wide:
                assert initial["counts"]["catalog"] > len(initial["catalog"])
            original_tool = "dynamic__record_message"
            known = {row["name"]: row for row in initial["catalog"]}
            advertised = {row["name"] for row in initial["requested"]}
            assert known[original_tool]["exposure"] == ("on demand" if deferred else "prepared")
            assert (original_tool in advertised) is not deferred
            assert any(row["name"] == "mcp:dynamic" and row["backend"].startswith("catalog ready")
                       for row in initial["sources"])
            last = opening["attempts"][-1]["sequence"]

            async def read_attached():
                from wairu.host.client import connect_host

                async with connect_host(workspace, command=(str(entry), *root, "host"), env=env, read_only=True) as client:
                    assert "turn.tools" in client.hello["capabilities"]
                    assert await client.turn_tools(turn["id"]) == opening
                    selected = await client.turn_tools(turn["id"], attempt=last)
                    assert original_tool in {row["name"] for row in selected["inventory"]["requested"]}
                    assert "original proposal" not in json.dumps(selected)

            asyncio.run(read_attached())
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            event_scope = (str(workspace.resolve()), "coding", turn["id"])
            [catalog_digest] = {event["body"]["mcp_catalog_sha256"] for event in journal.events(*event_scope)
                                if event["kind"] == "attempt.started"}
            assert len(catalog_digest) == 64
            requests = len(script.requests)
            run = [*launch, "--resume-turn", turn["id"]]
            calls.with_suffix(".addition").touch()
            calls.with_suffix(".descriptor").touch()
            with Peer(run, env, workspace, 45, tmp_path / "changed.log") as peer:
                peer.terminal(b"contract_changed: The recorded MCP tool catalog changed")
                assert not calls.exists() and len(script.requests) == requests
                peer.send(f"/tools saved {turn['id']} {last}\r".encode())
                peer.terminal(b"Source readiness")
                peer.terminal(b"Provider observation")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
            calls.with_suffix(".descriptor").unlink()
            with Peer(run, env, workspace, 45, tmp_path / "restored.log") as peer:
                allowed = b"/allow 1"
                assert peer.terminal(allowed, b"contract_changed: The recorded MCP tool catalog changed") == allowed
                peer.send(b"/allow 1\r")
                peer.terminal(b"The original message was recorded.")
                peer.send(b"Check the new tool in a fresh turn.\r")
                peer.terminal(b"The new entry is available.")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
            assert {event["body"]["mcp_catalog_sha256"] for event in journal.events(*event_scope)
                    if event["kind"] == "attempt.started"} == {catalog_digest}
        assert [json.loads(line) for line in calls.read_text().splitlines()] == [
            ["record_message", {"text": "original proposal"}],
        ]
        assert not script.failures

    @pytest.mark.parametrize("legacy", [False, True], ids=["eager", "deferred-legacy"])
    def test_recorded_local_approval_survives_mcp_startup_recovery(self, tmp_path, monkeypatch, legacy):
        from benchmarks import replacement as fixture
        from tests.integration.test_repl_route_picker import Script
        from wairu.sessions.journal import SessionJournal, contract_digest

        pytest.importorskip("avui")
        pytest.importorskip("openai")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

        import wairu

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        calls = tmp_path / "calls.jsonl"
        offline = calls.with_suffix(".offline")
        offline.touch()
        remote_tool = "dynamic__record_message"
        approval = b"/allow 1"

        class LocalApproval(Script):
            def answer(self, body):
                messages = body["messages"]
                tools = {tool["function"]["name"] for tool in body.get("tools", ())}
                if fixture.TITLE in json.dumps(messages) and not tools:
                    return "MCP startup fixture"
                if any(row["role"] == "user" and row.get("content") == "Check the restored connector."
                       for row in messages):
                    assert "read_mcp_output" in tools
                    discovery = fixture.native_feedback(messages, "discover")
                    if legacy and not discovery:
                        assert "find_tools" in tools and remote_tool not in tools
                        return "discover", "find_tools", {"query": remote_tool}
                    if legacy:
                        assert remote_tool in discovery[-1][1]
                    assert remote_tool in tools
                    return "The restored connector is available."
                assert not {"find_tools", "read_mcp_output"}.intersection(tools)
                assert not any(name.startswith("dynamic__") for name in tools)
                if result := fixture.native_feedback(messages, "local-check"):
                    assert result[-1][0] == "reply" and "Exit code: 0" in result[-1][1]
                    return "The approved local action ran."
                assert "run_command" in tools
                return "local-check", "run_command", {"command": "printf 'ran\\n' >> approved-local.txt"}

        with fixture.serve(script := LocalApproval()) as endpoint:
            env, _ = fixture.configure("wairu", tmp_path, endpoint)
            env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
            config = tmp_path / "wairu.toml"
            with config.open("a") as stream:
                stream.write(
                    f'\n[wairu.mcp.servers.dynamic]\ncommand = {json.dumps(sys.executable)}\n'
                    f'args = {json.dumps([str(CATALOG_SERVER), str(calls)])}\n'
                    f'deferred = {json.dumps(legacy)}\n'
                )
            entry = Path(sys.executable).with_name("wairu")
            root = ["--config", str(config)]
            launch = [*root, "run", "--engine", "lite", "--tui-backend", "avui",
                      "--provider", "deepseek", "--model", fixture.MODEL]
            original = [str(entry), *launch]
            if legacy:
                omit_empty_binding = """
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add_event = CodingReceipts.add

async def add(self, kind, *args, **body):
    if kind == "attempt.started":
        body.pop("mcp_catalog_sha256", None)
        body.pop("mcp_catalog_names", None)
        body.pop("mcp_catalog_blocked_names", None)
    return await add_event(self, kind, *args, **body)

CodingReceipts.add = add
main()
"""
                original = [sys.executable, "-P", "-c", omit_empty_binding, *launch]
            with Peer([*original, "--record-turns", "--session", "owner"], env, workspace,
                      45, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Run the local check.\r")
                peer.terminal(approval)
                peer.kill()
            local_effect = workspace / "approved-local.txt"
            assert not local_effect.exists() and not calls.exists()
            code, timed_out, output, error = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
            assert not timed_out and code == 0, error.decode()
            [turn] = json.loads(output)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            scope = (str(workspace.resolve()), "coding", turn["id"])
            [opened_attempt] = [row["body"] for row in journal.events(*scope) if row["kind"] == "attempt.started"]
            assert not any(row["name"].startswith("dynamic__") for row in opened_attempt["tool_inventory"]["catalog"])

            offline.unlink()
            with Peer([str(entry), *launch, "--resume-turn", turn["id"]], env, workspace,
                      45, tmp_path / "restored.log") as peer:
                assert peer.terminal(approval, b"contract_changed:") == approval
                assert not local_effect.exists()
                peer.send(approval + b"\r")
                approved = b"The approved local action ran."
                assert peer.terminal(approved, b"The request to the model failed") == approved, script.failures
                peer.send(b"Check the restored connector.\r")
                available = b"The restored connector is available."
                assert peer.terminal(available, b"The request to the model failed") == available, script.failures
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
            recovered_attempts = [row["body"] for row in journal.events(*scope) if row["kind"] == "attempt.started"]
            if legacy:
                assert "mcp_catalog_sha256" not in recovered_attempts.pop(0)
            assert recovered_attempts
            assert all(body["mcp_catalog_names"] == [] and body["mcp_catalog_sha256"] == contract_digest({})
                       for body in recovered_attempts)
        assert local_effect.read_text().splitlines() == ["ran"]
        assert not calls.exists() and not script.failures

    def test_headless_local_result_survives_mcp_startup_recovery(self, tmp_path):
        from benchmarks import replacement as fixture
        from tests.integration.test_repl_route_picker import Script

        pytest.importorskip("openai")
        import wairu

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        calls = tmp_path / "calls.jsonl"
        offline = calls.with_suffix(".offline")
        offline.touch()
        remote_tool = "dynamic__record_message"

        class LocalResult(Script):
            def answer(self, body):
                messages = body["messages"]
                tools = {tool["function"]["name"] for tool in body.get("tools", ())}
                if any(row["role"] == "user" and row.get("content") == "Check the restored connector."
                       for row in messages):
                    assert {remote_tool, "read_mcp_output"} <= tools
                    assert "dynamic__advance" not in tools
                    return "The connector is ready."
                assert "read_mcp_output" not in tools and not any(name.startswith("dynamic__") for name in tools)
                if result := fixture.native_feedback(messages, "local-check"):
                    assert result[-1][0] == "reply" and "Exit code: 0" in result[-1][1]
                    return "The local action ran once."
                return "local-check", "run_command", {"command": "printf 'ran\\n' >> checked.txt"}

        cut_after_result = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add_call = CodingReceipts.add_call

async def add(self, kind, step, wire_id, **body):
    await add_call(self, kind, step, wire_id, **body)
    if kind == "tool.result" and body["result"]["tool_name"] == "run_command":
        os._exit(75)

CodingReceipts.add_call = add
main()
"""
        with fixture.serve(script := LocalResult()) as endpoint:
            env, _ = fixture.configure("wairu", tmp_path, endpoint)
            env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
            config = tmp_path / "wairu.toml"
            with config.open("a") as stream:
                stream.write(
                    f'\n[wairu.mcp.servers.dynamic]\ncommand = {json.dumps(sys.executable)}\n'
                    f'args = {json.dumps([str(CATALOG_SERVER), str(calls)])}\n'
                )
            entry = Path(sys.executable).with_name("wairu")
            root = ["--config", str(config)]
            options = ["--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL, "--output-format", "json",
                       "--allowed-tools", f"run_command,{remote_tool}"]
            code, timed_out, _, stderr = fixture.invoke(
                sys.executable, ["-P", "-c", cut_after_result, *root, *options, "--record-turn", "-p", "Run the local check."],
                env, workspace, 60,
            )
            assert code == 75 and not timed_out, stderr.decode()
            marker = workspace / "checked.txt"
            assert marker.read_text().splitlines() == ["ran"]
            code, timed_out, output, stderr = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
            assert code == 0 and not timed_out, stderr.decode()
            [turn] = json.loads(output)

            offline.unlink()
            resume = [*root, *options, "--resume-turn", turn["id"]]
            code, timed_out, output, stderr = fixture.invoke(entry, resume, env, workspace, 60)
            assert code == 0 and not timed_out, (output.decode(), stderr.decode(), script.failures)
            settled = json.loads(output)
            assert settled["response"] == "The local action ran once."
            requests = len(script.requests)
            code, timed_out, output, stderr = fixture.invoke(entry, resume, env, workspace, 30)
            assert code == 0 and not timed_out, stderr.decode()
            assert json.loads(output) == settled and len(script.requests) == requests

            code, timed_out, output, stderr = fixture.invoke(
                entry, [*root, *options, "--record-turn", "-p", "Check the restored connector."], env, workspace, 45,
            )
            assert code == 0 and not timed_out, (output.decode(), stderr.decode(), script.failures)
            assert json.loads(output)["response"] == "The connector is ready."
        assert marker.read_text().splitlines() == ["ran"]
        assert not calls.exists() and not script.failures

    def test_headless_mcp_approval_and_recorded_resume(self, tmp_path, monkeypatch):
        pytest.importorskip("openai")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        import replacement as fixture

        import wairu

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        calls = tmp_path / "calls.jsonl"
        pid_file = calls.with_suffix(".pid")
        descriptor = calls.with_suffix(".descriptor")
        remote_tool = "dynamic__record_message"

        class Script:
            def __init__(self):
                from threading import Lock

                self.lock = Lock()
                self.requests = []
                self.failures = []
                self.approved = False

            def answer(self, body):
                messages = body["messages"]
                if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                    return "Headless MCP fixture"
                reply = fixture.native_feedback(messages, "mcp-note")
                if reply:
                    role, content, _ = reply[-1]
                    assert role == "reply"
                    assert json.loads(content) == {"text": "Received record_message"}
                    return "The message was recorded."
                tools = {tool["function"]["name"] for tool in body.get("tools", ())}
                if not self.approved:
                    assert "find_tools" not in tools and remote_tool not in tools
                    return "Approval was required."
                search = fixture.native_feedback(messages, "mcp-search")
                if not search:
                    assert "find_tools" in tools
                    assert not any(name.startswith("dynamic__") for name in tools)
                    return "mcp-search", "find_tools", {"query": remote_tool}
                assert [match["name"] for match in json.loads(search[-1][1])["matches"]] == [remote_tool]
                assert tools.intersection({"dynamic__advance", "dynamic__disconnect", remote_tool}) == {remote_tool}
                return "mcp-note", remote_tool, {"text": "headless proposal"}

        # Stop after the native search result has settled and before the corresponding provider request.
        cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add_call = CodingReceipts.add_call
async def checkpoint(self, kind, step, wire_id, **body):
    await add_call(self, kind, step, wire_id, **body)
    if kind == "tool.result" and body["result"]["tool_name"] == "find_tools":
        os._exit(75)
CodingReceipts.add_call = checkpoint
main()
"""
        script = Script()
        with fixture.serve(script) as endpoint:
            env, _ = fixture.configure("wairu", tmp_path, endpoint)
            env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
            config = tmp_path / "wairu.toml"
            base_config = config.read_text()

            def configure(source_env):
                config.write_text(
                    base_config
                    + f'\n[wairu.mcp.servers.dynamic]\ncommand = {json.dumps(sys.executable)}\n'
                    + f'args = {json.dumps([str(CATALOG_SERVER), str(calls), "disconnect"])}\n'
                    + 'deferred = true\n[wairu.mcp.servers.dynamic.env]\n'
                    + f'MCP_FIXTURE = {json.dumps(source_env)}\n'
                )

            configure("original")
            entry = Path(sys.executable).with_name("wairu")
            root = ["--config", str(config)]
            options = ["--provider", "deepseek", "--model", fixture.MODEL, "--output-format", "json"]
            prompt = ["-p", "Record one message through the MCP server."]
            approval = ["--allowed-tools", remote_tool]
            code, timed_out, stdout, stderr = fixture.invoke(entry, [*root, *options, *prompt], env, workspace, 45)
            assert not timed_out and code == 0, stderr.decode()
            denied = json.loads(stdout)
            assert denied["response"] == "Approval was required."
            assert not denied["tool_calls"]
            assert not calls.exists()
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)
            pid_file.unlink()
            script.approved = True

            code, timed_out, _, stderr = fixture.invoke(
                sys.executable, ["-c", cut, *root, *options, *approval, "--record-turn", *prompt], env, workspace, 45,
            )
            assert not timed_out and code == 75, stderr.decode()
            assert pid_file.exists() and not calls.exists()
            pid_file.unlink()
            code, timed_out, stdout, stderr = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
            assert not timed_out and code == 0, stderr.decode()
            [turn] = json.loads(stdout)
            resume = [*root, *options, *approval, "--resume-turn", turn["id"]]

            configure("changed")
            code, timed_out, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 45)
            assert not timed_out and code == 1, stderr.decode()
            assert json.loads(stdout)["state"] == "contract_changed"
            assert not pid_file.exists() and not calls.exists()

            configure("original")
            descriptor.touch()
            code, timed_out, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 45)
            assert not timed_out and code == 1, stderr.decode()
            refused = json.loads(stdout)
            assert refused["state"] == "contract_changed"
            assert "The recorded MCP tool catalog changed" in refused["detail"]
            assert not calls.exists()
            descriptor.unlink()

            code, timed_out, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 45)
            assert not timed_out and code == 0, stderr.decode()
            settled = json.loads(stdout)
            assert settled["response"] == "The message was recorded."
            assert [row for row in settled["tool_calls"] if row["name"] == remote_tool] == [
                {"name": remote_tool, "approved": True, "ok": True},
            ]
            assert [json.loads(line) for line in calls.read_text().splitlines()] == [
                ["record_message", {"text": "headless proposal"}],
            ]
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)
            pid_file.unlink()

            configure("changed")
            code, timed_out, stdout, stderr = fixture.invoke(entry, resume, env, workspace, 45)
            assert not timed_out and code == 0, stderr.decode()
            assert json.loads(stdout) == settled
            assert not pid_file.exists()
        assert not script.failures

    async def test_deferred_schema_isolated_to_later_steps_and_current_turn(self):
        def wire(name, arguments):
            return {"function": {"name": name, "arguments": arguments}}

        def proposal(*calls):
            return {"message": {"tool_calls": list(calls)}}

        source = MCPToolSource(_echo_server_config(allow=["echo"], deferred=True))
        llm = ScriptedLLMCore("unused", {})
        search = wire("find_tools", {"query": "echo"})
        echo = wire("echo__echo", {"text": "hello mcp"})
        llm._raw_seq = [proposal(search, echo), None, proposal(search), proposal(echo), None, proposal(echo), None]
        dispatcher = ToolDispatcher(llm, "sid", sources=[source], coding_loop=True)
        dispatcher.set_tool_allowlist(["find_tools", "echo__echo"])
        try:
            rejected = await dispatcher.run_turn("Search and invoke together", "SYS")
            assert not rejected.tools_executed
            assert "exclusive tool" in llm.chat_calls[-1]["message"]

            completed = await dispatcher.run_turn("Search first, then echo", "SYS")
            assert [result["tool_name"] for result in completed.tools_executed] == ["find_tools", "echo__echo"]
            assert completed.tools_executed[0]["result"] == {
                "matches": [{"name": "echo__echo", "description": "Echo the given text back."}],
            }
            assert "echo: hello mcp" in str(completed.tools_executed[1]["result"])
            assert [
                [tool.name for tool in (request["tools"] or [])] for request in llm.chat_calls
            ] == [["find_tools"]] * 3 + [["find_tools", "echo__echo"]] * 2

            rejected = await dispatcher.run_turn("Invoke a previously loaded tool", "SYS")
            assert not rejected.tools_executed
            assert "outside the advertised catalog" in llm.chat_calls[-1]["message"]
        finally:
            await source.close()

    async def test_dispatcher_executes_echo_tool_via_stdio(self):
        """Full path: config → source → dispatcher turn → MCP subprocess."""
        source = MCPToolSource(_echo_server_config(allow=["echo"]))
        llm = ScriptedLLMCore("echo__echo", {"text": "hello mcp"})
        dispatcher = ToolDispatcher(llm, "sid", tools=[], sources=[source])
        try:
            result = await dispatcher.run_turn("please echo", "SYS")

            assert result.response_text == "final answer"
            assert len(result.tools_executed) == 1
            executed = result.tools_executed[0]
            assert executed["tool_name"] == "echo__echo"
            assert executed["success"] is True
            assert "echo: hello mcp" in str(executed["result"])
            # The native tool schema reached the LLM on the first chat call.
            first_tools = llm.chat_calls[0]["tools"]
            assert first_tools is not None
            assert any(t.name == "echo__echo" for t in first_tools)
        finally:
            await source.close()
        assert source.state == "closed"

    async def test_live_progress_arrives_before_the_remote_tool_finishes(self, tmp_path):
        from inspect import signature

        from mcp.client.session import ClientSession

        if "progress_callback" not in signature(ClientSession.call_tool).parameters:
            pytest.skip("Requires the MCP SDK progress callback")
        calls = tmp_path / "progress.jsonl"
        source = MCPToolSource(_echo_server_config(
            name="dynamic", allow=["progress"], args=[str(CATALOG_SERVER), str(calls), "progress"],
        ))
        llm = ScriptedLLMCore("dynamic__progress", {})
        observed = asyncio.Event()
        updates = []

        def activity(name, arguments, status):
            if status == "progress":
                updates.append((name, arguments))
                observed.set()

        dispatcher = ToolDispatcher(llm, "sid", sources=[source], on_tool_activity=activity)
        turn = asyncio.create_task(dispatcher.run_turn("Check live progress.", "SYS"))
        try:
            await asyncio.wait_for(observed.wait(), timeout=10)
            assert not turn.done()
            [(name, update)] = updates
            assert name == "dynamic__progress"
            assert (update["step"], update["progress"], update["total"]) == (0, 2.0, 5.0)
            calls.with_suffix(".release").touch()
            result = await asyncio.wait_for(turn, timeout=10)
            assert result.response_text == "final answer"
            assert len(result.tools_executed) == 1 and result.tools_executed[0]["success"]
            assert update["call_id"] == result.tools_executed[0]["call_id"]
            assert calls.read_text().splitlines() == ['["progress", {}]']
            assert "private server notice" not in repr(llm.chat_calls)
        finally:
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
            await source.close()

    @pytest.mark.parametrize("recorded", [False, True], ids=["live", "recorded"])
    async def test_headless_jsonl_delivers_mcp_progress_before_settlement(self, tmp_path, recorded):
        from inspect import signature

        from mcp.client.session import ClientSession

        from benchmarks import replacement
        from tests.integration.test_companion_socket import local_host, ready_socket
        from tests.integration.test_repl_route_picker import Script
        from wairu.sessions.live_response import live_response_supported

        if "progress_callback" not in signature(ClientSession.call_tool).parameters:
            pytest.skip("Requires the MCP SDK progress callback")
        entry = Path(sys.executable).with_name("wairu")
        if not entry.is_file():
            pytest.skip("Requires the installed Wairu launcher")
        calls = tmp_path / "progress.jsonl"

        class ProgressScript(Script):
            def answer(self, body):
                if any(message["role"] == "tool" for message in body["messages"]):
                    return "The remote tool completed."
                return "progress-call", "dynamic__progress", {}

        script = ProgressScript()
        with replacement.serve(script) as endpoint:
            env, _ = replacement.configure("wairu", tmp_path, endpoint)
            config = tmp_path / "wairu.toml"
            with config.open("a") as profile:
                profile.write(
                    '\n[wairu.mcp.servers.dynamic]\n'
                    f'command={json.dumps(sys.executable)}\n'
                    f'args={json.dumps([str(CATALOG_SERVER), str(calls), "progress"])}\n'
                )
            flags = ["--config", str(config), "--allowed-tools", "dynamic__progress", "--output-format", "jsonl"]
            launch = [*flags, *(["--record-turn"] if recorded else []), "-p", "Track the remote tool."]
            child = await asyncio.create_subprocess_exec(
                str(entry), *launch, cwd=tmp_path, env=env, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            prefix = []
            try:
                async with asyncio.timeout(25):
                    while line := await child.stdout.readline():
                        prefix.append(json.loads(line))
                        if prefix[-1]["type"] == "tool.progress":
                            break
                progress = prefix[-1]
                assert progress["type"] == "tool.progress" and child.returncode is None
                assert {key: progress[key] for key in ("step", "call_id", "name", "progress", "total", "replayed")} == {
                    "step": 0, "call_id": "progress-call", "name": "dynamic__progress",
                    "progress": 2.0, "total": 5.0, "replayed": False,
                }
                if recorded:
                    [started] = [frame for frame in prefix if frame["type"] == "tool.started"]
                    assert progress["turn_id"] == started["turn_id"] and progress["effect_at"] == started["at"]
                    assert all(frame["type"] != "tool.activity" for frame in prefix)
                else:
                    assert "effect_at" not in progress and "turn_id" not in progress
                    assert any(frame["type"] == "tool.activity" and frame["status"] == "start" for frame in prefix)
                assert all(frame["type"] not in {"tool.settled", "result"} for frame in prefix)
                with ExitStack() as local:
                    observer = None
                    if recorded and live_response_supported():
                        directory = local.enter_context(TemporaryDirectory(prefix="wairu-mcp-"))
                        socket = Path(directory) / "host.sock"
                        observer = local.enter_context(local_host(tmp_path, Path(env["HOME"]), socket, "--read-only"))
                        async with ready_socket(observer, socket, tmp_path) as peer:
                            assert await peer.read_live_response(progress["turn_id"]) == {
                                "state": "idle", "attempt_seq": None, "turn_id": progress["turn_id"],
                                "tool_progress": {"effect_at": progress["effect_at"], "name": "dynamic__progress",
                                                  "progress": 2.0, "total": 5.0},
                            }
                        if find_spec("avui") is not None:
                            from tests.unit.test_avui_app import run_terminal_case

                            viewer_home = Path(directory) / "viewer"
                            viewer_home.mkdir()

                            def release():
                                calls.with_suffix(".release").touch()
                                return b""

                            await asyncio.to_thread(
                                run_terminal_case,
                                [str(entry), "turn", "attach", progress["turn_id"], "--socket", str(socket)],
                                {**env, "HOME": str(viewer_home), "TERM": "xterm-256color"},
                                [(b"MCP progress 2/5", release), (b"The remote tool completed.", b"\x11")],
                                cwd=tmp_path, line_input=False,
                            )
                            assert not (viewer_home / ".local/share/wairu/journal").exists()
                    calls.with_suffix(".release").touch()
                    stdout, stderr = await asyncio.wait_for(child.communicate(), 20)
                    if observer is not None:
                        async with ready_socket(observer, socket, tmp_path) as peer:
                            assert "tool_progress" not in await peer.read_live_response(progress["turn_id"])
                suffix = [json.loads(line) for line in stdout.splitlines()]
                assert child.returncode == 0, stderr.decode()
            finally:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
            assert suffix[-1]["result"]["response"] == "The remote tool completed."
            assert "private server notice" not in json.dumps(prefix + suffix)
            if recorded:
                code, timed_out, stdout, stderr = await asyncio.to_thread(
                    replacement.invoke, entry, [*flags, "--resume-turn", progress["turn_id"]], env, tmp_path, 25,
                )
                assert not timed_out and code == 0, stderr.decode()
                replay = [json.loads(line) for line in stdout.splitlines()]
                assert not any(frame["type"] == "tool.progress" for frame in replay)
                [settled] = [frame for frame in replay if frame["type"] == "tool.settled"]
                assert settled["call_id"] == progress["call_id"] and settled["ok"] and settled["replayed"]
                assert replay[-1]["replayed"] and replay[-1]["result"] == suffix[-1]["result"]
        assert calls.read_text().splitlines() == ['["progress", {}]']
        assert len(script.requests) == 2 and not script.failures

    async def test_single_round_rejects_mcp_arguments_before_approval_or_server_call(self, monkeypatch):
        source = MCPToolSource(_echo_server_config())
        approve = AsyncMock(return_value=True)
        execute = AsyncMock(wraps=source.execute)
        monkeypatch.setattr(source, "execute", execute)
        llm = ScriptedLLMCore("echo__echo", {"text": 42})
        dispatcher = ToolDispatcher(llm, "sid", sources=[source], approval_callback=approve)
        try:
            result = await dispatcher.run_turn("Echo a value", "SYS")
            assert not result.tools_executed
            approve.assert_not_awaited()
            execute.assert_not_awaited()
            assert "[invalid_args] echo__echo violates its argument schema (type)" in llm.chat_calls[1]["message"]
        finally:
            await source.close()

    async def test_approval_defaults_and_allowlist_against_real_server(self):
        source = MCPToolSource(_echo_server_config(allow=["echo"]))
        try:
            definitions = {td.name: td for td in source.get_tool_definitions()}
            assert set(definitions) == {"echo__echo", "echo__fail"}
            assert definitions["echo__echo"].requires_approval is False
            assert definitions["echo__echo"].risk_level == "low"
            assert definitions["echo__fail"].requires_approval is True
            assert definitions["echo__fail"].risk_level == "high"
            # Real FastMCP input schema passes through as an object schema.
            schema = definitions["echo__echo"].parameters
            assert schema.get("type") == "object"
            assert "text" in schema.get("properties", {})
        finally:
            await source.close()

    async def test_server_side_error_maps_to_error_dict(self):
        source = MCPToolSource(_echo_server_config())
        try:
            source.get_tool_definitions()
            value = await source.execute("echo__fail", {"text": "boom"})
            assert isinstance(value, dict)
            assert "error" in value
            assert "intentional failure: boom" in value["error"]
        finally:
            await source.close()

    async def test_multiple_calls_reuse_one_connection(self):
        source = MCPToolSource(_echo_server_config())
        try:
            first = await source.execute("echo__echo", {"text": "one"})
            second = await source.execute("echo__echo", {"text": "two"})
            assert "one" in str(first)
            assert "two" in str(second)
            assert source.state == "connected"
        finally:
            await source.close()


def _resource_server_config(**overrides: Any) -> MCPServerConfig:
    base: dict[str, Any] = {
        "name": "res",
        "command": sys.executable,
        "args": [str(RESOURCE_SERVER)],
    }
    base.update(overrides)
    return MCPServerConfig(**base)


class TestMCPResourcesPromptsEndToEnd:
    """Resources/prompts consumption against a real FastMCP server."""

    async def test_classic_mcp_inspects_the_existing_connection_without_calling_a_tool(self, capsys):
        from wairu.repl.commands import REPLCommandHandler

        source = MCPToolSource(_resource_server_config())
        session = SimpleNamespace(_mcp_sources=[source], _config_reload_lock=asyncio.Lock())
        handler = REPLCommandHandler(session)
        try:
            assert await handler.handle("/mcp")
            assert "res · stdio · new" in capsys.readouterr().out
            assert source.state == "new"
            for command, expected in [
                ("/mcp tools res", "res__echo"),
                ("/mcp tools res echo", '"required"'),
                ("/mcp resources res", "mem://doc.txt"),
                ("/mcp templates res", "MCP templates · res · 0"),
                ("/mcp read res mem://doc.txt", "the resource body"),
                ("/mcp prompts res", "text*"),
                ("/mcp prompt res summarize", "Required prompt arguments"),
                ("/mcp prompt res missing text=hello", "advertised by this MCP server"),
                ("/mcp prompt res summarize 'text=review this'", "Please summarize: review this"),
            ]:
                assert await handler.handle(command)
                assert expected in capsys.readouterr().out
            assert source.state == "connected"
        finally:
            await source.close()

    def test_avui_mcp_previews_stay_out_of_model_history(self, tmp_path):
        pytest.importorskip("avui")
        from tests.unit.test_avui_app import run_terminal_case

        script = f"""
import asyncio
import sys
from tests.unit.test_avui_app import ReviewSession
from wairu.plugins.mcp_bridge import MCPServerConfig, MCPToolSource
from wairu.tui.avui_app import WairuAvui

class Session(ReviewSession):
    async def _chat(self, prompt):
        raise AssertionError("MCP inspections must not become model prompts")

async def main():
    session = Session()
    source = MCPToolSource(MCPServerConfig("res", command=sys.executable, args=[{str(RESOURCE_SERVER)!r}]))
    session._mcp_sources = [source]
    session._config_reload_lock = asyncio.Lock()
    try:
        await WairuAvui(session).run()
    finally:
        await source.close()

asyncio.run(main())
"""
        run_terminal_case([sys.executable, "-B", "-c", script], {**os.environ, "TERM": "xterm-256color"}, [
            (b"Enter sends", b"/mcp prompts res\r"),
            (b"text*", b"/mcp prompt res summarize text=fixture\r"),
            (b"Please summarize: fixture", b"/mcp read res mem://doc.txt\r"),
            (b"the resource body", b"/quit\r"),
        ], cwd=tmp_path, dimensions=(28, 100), line_input=False)

    async def test_paged_resource_only_server_fences_cursors_and_scopes_reads(self):
        config = _resource_server_config(args=[str(PAGED_RESOURCE_SERVER)], expose_resources=True)
        source = MCPToolSource(config)
        other = MCPToolSource(config)
        try:
            names = {td.name for td in await asyncio.to_thread(source.get_tool_definitions)}
            assert names == {"res__list_resources", "res__list_resource_templates", "res__read_resource"}
            first = await source.execute("res__list_resources", {})
            cursor = first["next_cursor"]
            first["resources"][0]["uri"] = "memo://invented"
            with pytest.raises(ValueError, match="listed MCP resource URI"):
                await source.execute("res__read_resource", {"uri": "memo://invented"})
            assert len(first["resources"]) == 20 and cursor
            assert (await source.execute("res__list_resources", {"cursor": cursor}))["resources"][-1]["name"] == "Before change"
            with pytest.raises(ValueError, match="cursor is stale"):
                await other.execute("res__list_resources", {"cursor": cursor})
            templates = await source.execute("res__list_resource_templates", {})
            assert [row["name"] for row in templates["resourceTemplates"]] == ["Memo", "Report"]
            with pytest.raises(ValueError, match="cursor is stale"):
                await source.execute("res__list_resource_templates", {"cursor": cursor})

            result = await source.execute("res__read_resource", {
                "uri_template": templates["resourceTemplates"][0]["uriTemplate"],
                "variables": {"parts": ["first memo", "chapter/one"], "tag": "draft notes"},
            })
            assert result == {"uri": "memo://record/first%20memo/chapter%2Fone?tag=draft%20notes",
                              "text": "memo://record/first%20memo/chapter%2Fone?tag=draft%20notes"}
            with pytest.raises(ValueError, match="advertised by this MCP server"):
                await source.execute("res__read_resource", {"uri_template": "memo://foreign/{x}", "variables": {"x": "one"}})

            assert (await source.execute("res__read_resource", {"uri": "memo://item/0"}))["text"] == "memo://item/0"
            with pytest.raises(ValueError, match="cursor is stale"):
                await source.execute("res__list_resources", {"cursor": cursor})
            assert (await source.list_resources())[-1]["name"] == "After change"
            large = await source.execute("res__read_resource", {"uri": "memo://item/last"})
            assert large["truncated"] and len(large["text"].encode()) == MAX_RESOURCE_TEXT
        finally:
            await source.close()
            await other.close()

    async def test_model_can_discover_resources_through_the_tool_bus(self):
        source = MCPToolSource(_resource_server_config(args=[str(PAGED_RESOURCE_SERVER)], expose_resources=True))
        try:
            llm = ScriptedLLMCore("res__list_resource_templates", {})
            turn = await ToolDispatcher(llm, "resource-test", sources=[source]).run_turn("Find sources", "SYS")
            assert turn.tools_executed[0]["success"]
            rows = turn.tools_executed[0]["result"]["resourceTemplates"]
            assert [row["name"] for row in rows] == ["Memo", "Report"]
        finally:
            await source.close()

    async def test_list_resources_and_prompts(self):
        source = MCPToolSource(_resource_server_config())
        try:
            resources = await source.list_resources()
            assert [r["uri"] for r in resources] == ["mem://doc.txt"]
            assert resources[0]["name"] == "doc"

            prompts = await source.list_prompts()
            assert [p["name"] for p in prompts] == ["summarize"]
            assert prompts[0]["arguments"][0]["name"] == "text"
        finally:
            await source.close()

    async def test_read_resource_returns_body(self):
        source = MCPToolSource(_resource_server_config())
        try:
            value = await source.read_resource("mem://doc.txt")
            assert value["uri"] == "mem://doc.txt"
            assert "the resource body" in value["text"]
        finally:
            await source.close()

    async def test_expose_resources_adds_synthetic_read_tool(self):
        source = MCPToolSource(_resource_server_config(expose_resources=True))
        try:
            names = {td.name for td in source.get_tool_definitions()}
            assert "res__read_resource" in names
            # Reading through the synthetic tool routes to read_resource.
            value = await source.execute("res__read_resource", {"uri": "mem://doc.txt"})
            assert "the resource body" in value["text"]
        finally:
            await source.close()

    async def test_no_synthetic_tool_without_flag(self):
        source = MCPToolSource(_resource_server_config())
        try:
            names = {td.name for td in source.get_tool_definitions()}
            assert "res__read_resource" not in names
            assert names == {"res__echo"}
        finally:
            await source.close()


class TestMCPServeRoundTrip:
    """`wairu mcp serve` exposes only genuinely read-only builtin tools; a
    client can list + call one over an in-process FastMCP session."""

    async def test_real_registry_exposes_read_only_only(self):
        from mcp.shared.memory import create_connected_server_and_client_session as connect

        from wairu.plugins.mcp_server import build_wairu_mcp_server
        from wairu.plugins.registry import PluginRegistry
        from wairu.plugins.sources import RegistryToolSource

        registry = PluginRegistry(auto_enable_builtin=True)
        await registry.discover_and_load()
        source = RegistryToolSource(registry)
        try:
            server, exposed, skipped = build_wairu_mcp_server(source)
            # A read-only builtin is exposed; mutating ones are withheld.
            assert "read_file" in exposed
            assert "write_file" not in exposed
            assert "run_command" not in exposed
            assert "write_file" in skipped
            # Security: low-risk BUT state-mutating builtins must not cross the
            # HITL-less MCP boundary by default (they carry no idempotent
            # marker), even though their risk_level is "low".
            for mutating in ("note_save", "note_delete", "todo_write"):
                assert mutating not in exposed
                assert mutating in skipped
            # Their read-only siblings remain exposed.
            assert "note_load" in exposed
            assert "todo_read" in exposed

            async with connect(server._mcp_server) as client:
                await client.initialize()
                listing = await client.list_tools()
                names = {t.name for t in listing.tools}
                assert "read_file" in names
                assert "write_file" not in names
                # Call a real low-risk tool end-to-end.
                result = await client.call_tool("list_dir", {"path": "."})
                assert result.isError is False
                assert result.content and result.content[0].text
        finally:
            await registry.shutdown()

    async def test_allow_exposes_a_mutating_tool(self):
        from wairu.plugins.mcp_server import build_wairu_mcp_server
        from wairu.plugins.registry import PluginRegistry
        from wairu.plugins.sources import RegistryToolSource

        registry = PluginRegistry(auto_enable_builtin=True)
        await registry.discover_and_load()
        source = RegistryToolSource(registry)
        try:
            _server, exposed, _skipped = build_wairu_mcp_server(source, allow={"write_file"})
            assert "write_file" in exposed
        finally:
            await registry.shutdown()
