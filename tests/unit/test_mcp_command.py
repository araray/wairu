# tests/unit/test_mcp_command.py
"""
Unit tests for the `wairu mcp` CLI command (F1).

The user config path is redirected to a tmp file so tests never touch
~/.config/wairu/config.toml. `mcp test` is exercised against a fake
MCPToolSource — no MCP SDK or subprocess required, keeping the minimal CI
leg green.

Covers:
- text-level config editing helpers (block format/remove, env parsing)
- add: creates/updates [wairu.mcp.servers.<name>] preserving other content
- remove: deletes only the target block; errors when absent
- list: table output from merged config
- test: connect/list/disconnect flow and failure exit code
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.mcp import (
    _format_server_block,
    _parse_env_entries,
    _parse_host_port,
    _remove_server_block,
    _serve_allow_set,
)
from wairu.cli.main import app

runner = CliRunner()


@pytest.fixture()
def user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the user config to a tmp file and return its path."""
    path = tmp_path / "config.toml"
    monkeypatch.setattr("wairu.config.get_user_config_path", lambda: path)
    return path


# =========================================================================
# Text-editing helpers
# =========================================================================


class TestConfigEditingHelpers:
    def test_format_block_is_valid_toml(self):
        block = _format_server_block(
            "demo",
            "python",
            ["-m", "server"],
            {"API_KEY": "s3cr3t \"quoted\""},
            ["echo", "search"],
        )
        parsed = tomllib.loads(block)
        server = parsed["wairu"]["mcp"]["servers"]["demo"]
        assert server["command"] == "python"
        assert server["args"] == ["-m", "server"]
        assert server["env"] == {"API_KEY": 's3cr3t "quoted"'}
        assert server["enabled"] is True
        assert server["allow"] == ["echo", "search"]

    def test_toggle_changes_only_selected_profile_flag(self, user_config, tmp_path):
        original = (
            '# Keep this comment.\n[wairu.mcp.servers."demo server"]\n'
            'enabled = true # Keep this one.\ncommand = "unavailable-fixture"\n'
            '[wairu.mcp.servers.other]\ncommand = "other-fixture"\n'
        )
        profile = tmp_path / "explicit.toml"
        profile.write_text(original)
        profile.chmod(0o640)
        user_config.write_text(original)
        args = ["--config", str(profile), "mcp"]
        result = runner.invoke(app, [*args, "disable", "demo server"])
        assert result.exit_code == 0, result.output
        assert profile.read_text() == original.replace("enabled = true", "enabled = false")
        assert profile.stat().st_mode & 0o777 == 0o640
        assert user_config.read_text() == original
        assert runner.invoke(app, [*args, "enable", "unknown"]).exit_code != 0
        assert runner.invoke(app, [*args, "enable", "demo server"]).exit_code == 0
        assert profile.read_text() == original

    def test_remove_block_preserves_everything_else(self):
        text = (
            "# my precious comment\n"
            "[wairu]\n"
            'default_provider = "ollama"\n'
            "\n"
            "[wairu.mcp.servers.gone]\n"
            'command = "x"\n'
            "enabled = true\n"
            "\n"
            "[wairu.mcp.servers.kept]\n"
            'command = "y"\n'
        )
        new_text, removed = _remove_server_block(text, "gone")
        assert removed is True
        assert "# my precious comment" in new_text
        assert 'default_provider = "ollama"' in new_text
        assert "[wairu.mcp.servers.gone]" not in new_text
        assert 'command = "x"' not in new_text
        assert "[wairu.mcp.servers.kept]" in new_text
        assert 'command = "y"' in new_text
        # Still valid TOML afterwards.
        parsed = tomllib.loads(new_text)
        assert list(parsed["wairu"]["mcp"]["servers"]) == ["kept"]

    def test_remove_block_absent_returns_unchanged(self):
        text = "[wairu]\nx = 1\n"
        new_text, removed = _remove_server_block(text, "nope")
        assert removed is False
        assert new_text == text

    def test_parse_env_entries(self):
        assert _parse_env_entries(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}

    def test_parse_env_entries_invalid(self):
        import typer

        with pytest.raises(typer.Exit):
            _parse_env_entries(["NOEQUALS"])


# =========================================================================
# add / remove
# =========================================================================


class TestAddRemove:
    def test_add_creates_user_config(self, user_config: Path):
        # Dashed server arguments go after `--` (standard click convention).
        result = runner.invoke(
            app,
            ["mcp", "add", "demo", "python", "--allow", "echo", "--", "-m", "demo_server"],
        )
        assert result.exit_code == 0, result.output
        parsed = tomllib.loads(user_config.read_text())
        server = parsed["wairu"]["mcp"]["servers"]["demo"]
        assert server["command"] == "python"
        assert server["args"] == ["-m", "demo_server"]
        assert server["allow"] == ["echo"]
        assert server["enabled"] is True

    def test_add_preserves_existing_content(self, user_config: Path):
        user_config.write_text(
            "# keep me\n[wairu]\ndefault_provider = \"ollama\"  # inline comment\n"
        )
        result = runner.invoke(app, ["mcp", "add", "demo", "srv"])
        assert result.exit_code == 0, result.output
        text = user_config.read_text()
        assert "# keep me" in text
        assert "# inline comment" in text
        parsed = tomllib.loads(text)
        assert parsed["wairu"]["default_provider"] == "ollama"
        assert parsed["wairu"]["mcp"]["servers"]["demo"]["command"] == "srv"

    def test_add_replaces_existing_server(self, user_config: Path):
        runner.invoke(app, ["mcp", "add", "demo", "old-cmd"])
        result = runner.invoke(app, ["mcp", "add", "demo", "new-cmd", "--env", "K=V"])
        assert result.exit_code == 0, result.output
        parsed = tomllib.loads(user_config.read_text())
        servers = parsed["wairu"]["mcp"]["servers"]
        assert list(servers) == ["demo"]
        assert servers["demo"]["command"] == "new-cmd"
        assert servers["demo"]["env"] == {"K": "V"}

    def test_add_invalid_name_rejected(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "add", "bad.name", "srv"])
        assert result.exit_code == 1
        assert not user_config.exists()

    def test_add_requires_command(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "add", "demo"])
        assert result.exit_code == 1

    def test_remove_deletes_only_target(self, user_config: Path):
        runner.invoke(app, ["mcp", "add", "one", "srv-one"])
        runner.invoke(app, ["mcp", "add", "two", "srv-two"])
        result = runner.invoke(app, ["mcp", "remove", "one"])
        assert result.exit_code == 0, result.output
        parsed = tomllib.loads(user_config.read_text())
        assert list(parsed["wairu"]["mcp"]["servers"]) == ["two"]

    def test_remove_missing_server_errors(self, user_config: Path):
        user_config.write_text("[wairu]\n")
        result = runner.invoke(app, ["mcp", "remove", "ghost"])
        assert result.exit_code == 1

    def test_remove_without_config_errors(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "remove", "ghost"])
        assert result.exit_code == 1


# =========================================================================
# list
# =========================================================================


class TestList:
    def test_list_empty(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "list"])
        assert result.exit_code == 0
        assert "No MCP servers configured" in result.output

    def test_list_shows_servers(self, user_config: Path):
        user_config.write_text(
            "[wairu.mcp.servers.alpha]\n"
            'command = "alpha-mcp"\n'
            'allow = ["echo"]\n'
            "\n"
            "[wairu.mcp.servers.beta]\n"
            'command = "beta-mcp"\n'
            "enabled = false\n"
        )
        result = runner.invoke(app, ["mcp"])  # default action = list
        assert result.exit_code == 0
        assert "alpha" in result.output
        assert "beta" in result.output
        assert "enabled" in result.output
        assert "disabled" in result.output

    def test_unknown_action_errors(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "frobnicate"])
        assert result.exit_code == 1


# =========================================================================
# test action
# =========================================================================


class _FakeSource:
    """MCPToolSource double for the `mcp test` flow."""

    def __init__(self, server: Any, **_kwargs: Any) -> None:
        self.server = server
        self.state = "new"
        self.closed = 0

    def get_tool_definitions(self) -> list[Any]:
        from wairu.plugins.base import ToolDefinition

        async def handler(**kwargs: Any) -> Any:
            return kwargs

        self.state = "connected"
        return [
            ToolDefinition(
                name=f"{self.server.name}__echo",
                description="Echo",
                parameters={"type": "object", "properties": {}},
                handler=handler,
                requires_approval=True,
                risk_level="high",
            )
        ]

    async def list_resources(self) -> list[Any]:
        return []

    async def list_prompts(self) -> list[Any]:
        return []

    async def read_resource(self, uri: str) -> Any:
        return {"uri": uri, "text": ""}

    async def close(self) -> None:
        self.closed += 1


class _FailingSource(_FakeSource):
    def get_tool_definitions(self) -> list[Any]:
        self.state = "failed"
        return []


class TestTestAction:
    def test_test_unknown_server(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "test", "ghost"])
        assert result.exit_code == 1
        assert "not configured" in result.output

    def test_test_lists_tools(self, user_config: Path, monkeypatch: pytest.MonkeyPatch):
        user_config.write_text('[wairu.mcp.servers.demo]\ncommand = "demo-mcp"\n')
        monkeypatch.setattr("wairu.plugins.mcp_bridge.MCPToolSource", _FakeSource)
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: True)
        result = runner.invoke(app, ["mcp", "test", "demo"])
        assert result.exit_code == 0, result.output
        assert "demo__echo" in result.output
        assert "1 tool(s)" in result.output

    def test_test_connection_failure_exits_nonzero(
        self, user_config: Path, monkeypatch: pytest.MonkeyPatch
    ):
        user_config.write_text('[wairu.mcp.servers.demo]\ncommand = "demo-mcp"\n')
        monkeypatch.setattr("wairu.plugins.mcp_bridge.MCPToolSource", _FailingSource)
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: True)
        result = runner.invoke(app, ["mcp", "test", "demo"])
        assert result.exit_code == 1
        assert "Could not connect" in result.output

    def test_test_without_sdk_exits_nonzero(
        self, user_config: Path, monkeypatch: pytest.MonkeyPatch
    ):
        user_config.write_text('[wairu.mcp.servers.demo]\ncommand = "demo-mcp"\n')
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: False)
        result = runner.invoke(app, ["mcp", "test", "demo"])
        assert result.exit_code == 1
        assert "wairu[mcp]" in result.output


class TestHelp:
    def test_mcp_help(self):
        result = runner.invoke(app, ["mcp", "--help"])
        assert result.exit_code == 0
        assert "list" in result.output
        assert "add" in result.output


# =========================================================================
# add — sse/http transports
# =========================================================================


class TestAddTransport:
    def test_add_sse_writes_transport_and_url(self, user_config: Path):
        result = runner.invoke(
            app,
            [
                "mcp", "add", "remote",
                "--transport", "sse",
                "--url", "https://mcp.example/sse",
                "--header", "Authorization=Bearer x",
                "--allow", "search",
            ],
        )
        assert result.exit_code == 0, result.output
        parsed = tomllib.loads(user_config.read_text())
        server = parsed["wairu"]["mcp"]["servers"]["remote"]
        assert server["transport"] == "sse"
        assert server["url"] == "https://mcp.example/sse"
        assert server["headers"] == {"Authorization": "Bearer x"}
        assert server["allow"] == ["search"]
        assert "command" not in server

    def test_add_http_transport(self, user_config: Path):
        result = runner.invoke(
            app, ["mcp", "add", "h", "--transport", "http", "--url", "https://h/mcp"]
        )
        assert result.exit_code == 0, result.output
        server = tomllib.loads(user_config.read_text())["wairu"]["mcp"]["servers"]["h"]
        assert server["transport"] == "http"
        assert server["url"] == "https://h/mcp"

    def test_add_sse_requires_url(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "add", "remote", "--transport", "sse"])
        assert result.exit_code == 1
        assert "--url is required" in result.output


# =========================================================================
# list — transport-aware display
# =========================================================================


class TestListTransport:
    def test_list_shows_transport_and_endpoint(self, user_config: Path):
        user_config.write_text(
            "[wairu.mcp.servers.remote]\n"
            'transport = "sse"\n'
            'url = "https://mcp.example/sse"\n'
        )
        result = runner.invoke(app, ["mcp"])
        assert result.exit_code == 0
        assert "sse" in result.output
        assert "mcp.example" in result.output


# =========================================================================
# resources / prompts
# =========================================================================


class _ResourcefulSource(_FakeSource):
    """A source that also offers one resource and one prompt."""

    async def list_resources(self) -> list[Any]:
        self.state = "connected"
        return [
            {"uri": "mem://doc", "name": "doc", "description": "A doc", "mimeType": "text/plain"}
        ]

    async def list_prompts(self) -> list[Any]:
        self.state = "connected"
        return [
            {"name": "summarize", "description": "Summarize",
             "arguments": [{"name": "text", "description": "", "required": True}]}
        ]

    async def list_resource_templates(self) -> list[Any]:
        self.state = "connected"
        return [{"uriTemplate": "mem://doc/{name}", "name": "Named memo", "description": "[literal]", "mimeType": "text/plain"}]

    async def read_resource(self, uri: str) -> Any:
        self.state = "connected"
        return {"uri": uri, "text": f"contents of {uri}"}


class TestResourcesPrompts:
    def _configure(self, user_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        user_config.write_text('[wairu.mcp.servers.demo]\ncommand = "demo-mcp"\n')
        monkeypatch.setattr("wairu.plugins.mcp_bridge.MCPToolSource", _ResourcefulSource)
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: True)

    def test_resources_lists(self, user_config: Path, monkeypatch: pytest.MonkeyPatch):
        self._configure(user_config, monkeypatch)
        result = runner.invoke(app, ["mcp", "resources", "demo"])
        assert result.exit_code == 0, result.output
        assert "mem://doc" in result.output

    def test_resources_read(self, user_config: Path, monkeypatch: pytest.MonkeyPatch):
        self._configure(user_config, monkeypatch)
        result = runner.invoke(app, ["mcp", "resources", "demo", "--read", "mem://doc"])
        assert result.exit_code == 0, result.output
        assert "contents of mem://doc" in result.output

    def test_templates_list(self, user_config: Path, monkeypatch: pytest.MonkeyPatch):
        self._configure(user_config, monkeypatch)
        result = runner.invoke(app, ["mcp", "templates", "demo"])
        assert result.exit_code == 0, result.output
        assert "mem://doc/{name}" in result.output and "[literal]" in result.output

    def test_prompts_lists(self, user_config: Path, monkeypatch: pytest.MonkeyPatch):
        self._configure(user_config, monkeypatch)
        result = runner.invoke(app, ["mcp", "prompts", "demo"])
        assert result.exit_code == 0, result.output
        assert "summarize" in result.output

    def test_resources_unknown_server_errors(self, user_config: Path):
        result = runner.invoke(app, ["mcp", "resources", "ghost"])
        assert result.exit_code == 1
        assert "not configured" in result.output


# =========================================================================
# serve
# =========================================================================


class TestServeHelpers:
    def test_parse_host_port_full(self):
        assert _parse_host_port("0.0.0.0:9000") == ("0.0.0.0", 9000)

    def test_parse_host_port_bare_port(self):
        assert _parse_host_port(":8123") == ("127.0.0.1", 8123)

    def test_parse_host_port_bare_host(self):
        assert _parse_host_port("myhost") == ("myhost", 8000)

    def test_parse_host_port_invalid(self):
        import typer

        with pytest.raises(typer.Exit):
            _parse_host_port("host:notaport")

    def test_serve_allow_set_merges_flags_and_config(
        self, tmp_path: Path
    ):
        config = tmp_path / "config.toml"
        config.write_text("[wairu.mcp.serve]\nallow = [\"write_file\"]\n")
        allow = _serve_allow_set(config, ["run_command,patch_file", "edit_file"])
        assert allow == {"write_file", "run_command", "patch_file", "edit_file"}

    def test_serve_allow_set_empty(self, tmp_path: Path):
        assert _serve_allow_set(tmp_path / "missing.toml", []) == set()


class TestServeCLI:
    def test_serve_without_sdk_errors(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: False)
        result = runner.invoke(app, ["mcp", "serve"])
        assert result.exit_code == 1
        assert "wairu[mcp]" in result.output

    def test_serve_rejects_both_transports(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("wairu.cli.commands.mcp._sdk_available", lambda: True)
        result = runner.invoke(
            app, ["mcp", "serve", "--sse", "127.0.0.1:9", "--http", "127.0.0.1:10"]
        )
        assert result.exit_code == 1
        assert "only one" in result.output
