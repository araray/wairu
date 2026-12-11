"""Exercise an atomic MCP profile reload in the real AVUI host."""

import asyncio
import json
import os
import sys
import tomllib
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_mcp_toggle_refuses_to_edit_profile_with_pending_turn(tmp_path):
    from wairu.repl.mcp_commands import is_mcp_update, mcp_report

    async def pending_turn():
        return "pending"

    config = tmp_path / "wairu.toml"
    original = b'[wairu.mcp.servers.demo]\ncommand = "fixture"\n'
    config.write_bytes(original)
    session = SimpleNamespace(active_engine="lite", config_path=config, _tool_dispatcher=object(),
                              _pending_recorded_turn=pending_turn, _config_reload_lock=asyncio.Lock())
    assert is_mcp_update("/mcp\t'DISABLE' demo")
    with pytest.raises(ValueError, match="pending recorded turn"):
        await mcp_report(session, "'DISABLE' demo")
    assert config.read_bytes() == original


@pytest.mark.asyncio
async def test_mcp_toggle_does_not_publish_other_profile_edits(tmp_path, monkeypatch):
    from wairu.plugins.mcp_bridge import MCPServerConfig
    from wairu.repl import config_reload

    async def no_pending_turn():
        return None

    config = tmp_path / "wairu.toml"
    config.write_text('[wairu.mcp.servers.demo]\ncommand="fixture"\n[wairu.mcp.servers.other]\ncommand="new"\n')
    current = [MCPServerConfig("demo", command="fixture"), MCPServerConfig("other", command="old")]
    session = SimpleNamespace(active_engine="lite", config_path=config, _config={}, _tool_dispatcher=object(),
                              _pending_recorded_turn=no_pending_turn, _mcp_server_configs=current)

    async def candidate(_):
        return None, [MCPServerConfig("demo", command="fixture", enabled=False), MCPServerConfig("other", command="new")]

    async def unexpected_publish(*args, **kwargs):
        pytest.fail("A toggle must not apply another server's change")

    monkeypatch.setattr(config_reload, "_mcp_reload_candidate", candidate)
    monkeypatch.setattr(config_reload, "_replace_mcp_sources", unexpected_publish)
    result = await config_reload.set_mcp_enabled(session, "demo", False)
    assert "Other MCP settings changed on disk" in result
    assert session._mcp_server_configs is current
    assert tomllib.loads(config.read_text())["wairu"]["mcp"]["servers"]["demo"]["enabled"] is False


@pytest.mark.asyncio
async def test_reload_finishes_retiring_sources_after_cancellation(monkeypatch):
    from wairu.repl import config_reload

    started, finish, disconnected = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def close():
        started.set()
        await finish.wait()
        disconnected.set()

    async def no_pending_turn():
        return None

    source = SimpleNamespace(server=SimpleNamespace(name="removed"), close=close)
    published = []
    session = SimpleNamespace(
        active_engine="lite", config_path=None, _config={}, _mcp_sources=[source], _rune_catalog=None,
        _tool_dispatcher=SimpleNamespace(replace_mcp_sources=published.append),
        _pending_recorded_turn=no_pending_turn,
    )
    monkeypatch.setattr(config_reload, "resolve_config", lambda *args, **kwargs: SimpleNamespace(layers=(), values={}, mcp={}))
    reload_task = asyncio.create_task(config_reload.reload_mcp_configuration(session))
    await asyncio.wait_for(started.wait(), timeout=5)
    reload_task.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(reload_task, timeout=5)
    assert published == [[]] and session._mcp_sources == []
    assert disconnected.is_set()


def test_live_reload_keeps_old_tools_on_failure_and_revokes_the_old_grant(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    server = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_catalog_server.py"
    old_calls = tmp_path / "old.jsonl"
    new_calls = tmp_path / "new.jsonl"
    remote = "demo__record_message"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, message):
            messages = message["messages"]
            if fixture.TITLE in json.dumps(messages) and not message.get("tools"):
                return "MCP reload fixture"
            prompt = next(row["content"] for row in reversed(messages) if row["role"] == "user" and "Reload probe " in str(row["content"]))
            label = prompt.split("Reload probe ", 1)[1].split(".", 1)[0]
            tools = {tool["function"]["name"]: tool["function"] for tool in message.get("tools", [])}
            if label == "retired":
                assert remote not in tools
                return "The retired tool is absent."
            call_id = f"reload-{label}"
            reply = fixture.native_feedback(messages, call_id)
            if reply:
                assert json.loads(reply[-1][1]) == {"text": "Received record_message"}
                return f"Probe {label} recorded."
            assert remote in tools
            if label == "retained":
                assert tools[remote]["description"] == "Revised description"
            return call_id, remote, {"text": label}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = tmp_path / "wairu.toml"
        base = profile.read_text()

        def write_profile(calls, *, allow=False, bad_server=False, restart=False):
            text = base.replace('tool_loop="coding"', 'tool_loop="legacy"') if restart else base
            text += f'\n[wairu.mcp.servers.demo]\ncommand = {json.dumps(sys.executable)}\n'
            text += f'args = {json.dumps([str(server), str(calls), "disconnect"])}\n'
            if allow:
                text += 'allow = ["record_message"]\n'
            else:
                text += 'allow = []\n'
            if bad_server:
                text += '\n[wairu.mcp.servers.bad]\ncommand = "no-such-wairu-test-program"\n'
            profile.write_text(text)

        def definition():
            return tomllib.loads(profile.read_text())["wairu"]["mcp"]["servers"]["demo"]

        write_profile(old_calls, allow=True)
        entry = Path(sys.executable).with_name("wairu")
        launch = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL, "--record-turns", "--session", "owner"]
        with Peer(launch, env, workspace, 60, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tools sources mcp:demo\r")
            peer.terminal(b"not started")
            peer.terminal(b"configured approval exemptions")
            assert not old_calls.with_suffix(".pid").exists()
            peer.send(f"/tools explain {remote}\r".encode())
            peer.terminal(b"No known tool named")
            assert not old_calls.with_suffix(".pid").exists()
            peer.send(b"Reload probe first.\r")
            peer.terminal(b"Probe first recorded.")
            peer.terminal(b"turn 1")
            old_pid = int(old_calls.with_suffix(".pid").read_text())
            peer.send(f"/tools explain {remote}\r".encode())
            peer.terminal(b"no per-call prompt")

            profile.write_text("[broken-profile\n")
            old_calls.with_suffix(".descriptor").touch()
            peer.send(b"/mcp reconnect demo\r")
            peer.terminal(b"Reconnected MCP server demo. 3 tools.")
            with pytest.raises(ProcessLookupError):
                os.kill(old_pid, 0)
            old_pid = int(old_calls.with_suffix(".pid").read_text())
            os.kill(old_pid, 0)
            peer.send(b"/config reload\r")
            peer.terminal(b"Configuration reload rejected the cli layer")
            write_profile(new_calls, bad_server=True)
            peer.send(b"/config reload\r")
            peer.terminal(b"MCP reload could not discover")
            os.kill(old_pid, 0)
            with pytest.raises(ProcessLookupError):
                os.kill(int(new_calls.with_suffix(".pid").read_text()), 0)

            write_profile(new_calls, restart=True)
            peer.send(b"/config reload\r")
            peer.terminal(b"Restart required for wairu.protocol.tool_loop")
            peer.send(b"Reload probe retained.\r")
            peer.terminal(b"Probe retained recorded.")
            peer.terminal(b"COMPLETE]")
            peer.send(b"/settings wairu.mcp.servers.demo.allow\r")
            peer.terminal(b'wairu.mcp.servers.demo.allow = ["record_message"]')
            peer.send(b"\x1b")
            peer.terminal(b"turn 2")

            write_profile(new_calls)
            peer.send(b"/config reload\r")
            peer.terminal(b"Reloaded MCP configuration")
            with pytest.raises(ProcessLookupError):
                os.kill(old_pid, 0)
            peer.send(b"/settings wairu.mcp.servers.demo.allow\r")
            peer.terminal(b"wairu.mcp.servers.demo.allow = []")
            peer.send(b"\x1b")
            peer.terminal(b"tokens: in")
            peer.send(f"/tools explain {remote}\r".encode())
            peer.terminal("Approval policy · ask".encode())
            peer.send(b"Reload probe changed.\r")
            peer.terminal(b"/allow 1")
            assert not new_calls.exists()
            peer.send(b"/allow 1\r")
            peer.terminal(b"Probe changed recorded.")
            peer.terminal(b"COMPLETE]")
            peer.send(b"/settings wairu.mcp.servers.demo.allow\r")
            peer.terminal(b"wairu.mcp.servers.demo.allow = []")
            peer.send(b"\x1b")
            peer.terminal(b"turn 3")

            live_pid = int(new_calls.with_suffix(".pid").read_text())
            peer.send(b"/mcp 'disable' demo\r")
            peer.terminal(b"Disabled MCP server demo")
            assert definition()["enabled"] is False
            with pytest.raises(ProcessLookupError):
                os.kill(live_pid, 0)
            peer.send(b"/mcp\r")
            peer.terminal(b"disabled in profile")
            peer.send(f"/tools explain {remote}\r".encode())
            peer.terminal(b"No known tool named")
            peer.send(b"/mcp enable demo\r")
            peer.terminal(b"Enabled MCP server demo")
            assert definition()["enabled"] is True
            live_pid = int(new_calls.with_suffix(".pid").read_text())
            os.kill(live_pid, 0)
            peer.send(f"/tools explain {remote}\r".encode())
            peer.terminal("Approval policy · ask".encode())

            profile.write_text(base)
            peer.send(b"/config reload\r")
            peer.terminal(b"0 enabled servers")
            peer.send(b"Reload probe retired.\r")
            peer.terminal(b"The retired tool is absent.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert [json.loads(line)[1]["text"] for line in old_calls.read_text().splitlines()] == ["first", "retained"]
        assert [json.loads(line)[1]["text"] for line in new_calls.read_text().splitlines()] == ["changed"]
    assert not script.failures
