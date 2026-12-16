# tests/unit/test_plugin_system.py
"""
Unit tests for the Wairu plugin system (Phase 6).

Tests cover:
- ToolDefinition dataclass
- PluginMetadata dataclass
- @tool decorator (signature introspection, parameter extraction)
- WairuPlugin base class (lifecycle, tool discovery, metadata)
- PluginRegistry (discover, load, enable/disable, tool aggregation, shutdown)
- ShellPlugin (built-in plugin with run_command, read_file, write_file)
- Backwards compatibility (PluginBase alias)
"""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
import tempfile
from pathlib import Path
from typing import ClassVar

import pytest

from wairu.plugins.base import (
    PluginBase,
    PluginMetadata,
    ToolDefinition,
    WairuPlugin,
    tool,
)
from wairu.plugins.registry import PluginRegistry

# ======================================================================
# Fixtures & helpers
# ======================================================================


class SamplePlugin(WairuPlugin):
    """Minimal concrete plugin for testing."""

    name = "sample"
    version = "1.2.3"
    description = "A sample plugin"
    author = "Test"
    homepage = "https://example.com"
    tags: ClassVar[list[str]] = ["test"]

    async def initialize(self) -> None:
        self._initialized = True

    @tool(description="Greet someone")
    async def greet(self, name: str) -> str:
        return f"Hello, {name}!"

    @tool(description="Add two numbers", risk_level="low")
    async def add(self, a: int, b: int = 0) -> int:
        return a + b

    @tool(description="Dangerous op", requires_approval=True, risk_level="high")
    async def danger(self, target: str) -> str:
        return f"Did dangerous thing to {target}"


class MinimalPlugin(WairuPlugin):
    """Plugin with no tools."""

    name = "minimal"
    version = "0.1.0"
    description = "Minimal"

    async def initialize(self) -> None:
        self._initialized = True


class FailingPlugin(WairuPlugin):
    """Plugin whose initialize() raises."""

    name = "failing"
    version = "0.0.1"
    description = "Always fails"

    async def initialize(self) -> None:
        raise RuntimeError("Init failed on purpose")


class SessionAwarePlugin(WairuPlugin):
    """Plugin that tracks session events."""

    name = "session_aware"
    version = "1.0.0"
    description = "Tracks sessions"

    def __init__(self, config=None):
        super().__init__(config)
        self.sessions_started: list[str] = []
        self.sessions_ended: list[str] = []
        self.messages: list[tuple[str, str]] = []

    async def initialize(self) -> None:
        self._initialized = True

    async def on_session_start(self, session_id: str) -> None:
        self.sessions_started.append(session_id)

    async def on_session_end(self, session_id: str) -> None:
        self.sessions_ended.append(session_id)

    async def on_message(self, message: str, session_id: str) -> str | None:
        self.messages.append((message, session_id))
        if message == "intercept":
            return "intercepted!"
        return None


# ======================================================================
# ToolDefinition tests
# ======================================================================


class TestToolDefinition:
    """Tests for the ToolDefinition dataclass."""

    def test_create_basic(self):
        td = ToolDefinition(
            name="test",
            description="A test tool",
            parameters={"input": {"type": "string", "required": True}},
            handler=lambda: None,
        )
        assert td.name == "test"
        assert td.description == "A test tool"
        assert td.requires_approval is False
        assert td.risk_level == "low"

    def test_create_with_approval(self):
        td = ToolDefinition(
            name="risky",
            description="Risky",
            parameters={},
            handler=lambda: None,
            requires_approval=True,
            risk_level="high",
        )
        assert td.requires_approval is True
        assert td.risk_level == "high"


# ======================================================================
# PluginMetadata tests
# ======================================================================


class TestPluginMetadata:
    """Tests for the PluginMetadata dataclass."""

    def test_create_minimal(self):
        meta = PluginMetadata(name="x", version="1.0", description="desc")
        assert meta.name == "x"
        assert meta.author == ""
        assert meta.tags == []
        assert meta.dependencies == []

    def test_create_full(self):
        meta = PluginMetadata(
            name="full",
            version="2.0",
            description="Full metadata",
            author="Author",
            homepage="https://example.com",
            dependencies=["aiohttp"],
            tags=["net"],
        )
        assert meta.author == "Author"
        assert meta.homepage == "https://example.com"
        assert meta.dependencies == ["aiohttp"]
        assert meta.tags == ["net"]


# ======================================================================
# @tool decorator tests
# ======================================================================


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def test_basic_decoration(self):
        @tool(description="Say hello")
        async def hello(self, name: str) -> str:
            return f"Hello {name}"

        assert hasattr(hello, "_tool_definition")
        td = hello._tool_definition
        assert td.name == "hello"
        assert td.description == "Say hello"
        assert "name" in td.parameters
        assert td.parameters["name"]["type"] == "string"
        assert td.parameters["name"].get("required") is True

    def test_parameter_types(self):
        @tool(description="Multi-type")
        async def multi(
            self,
            s: str,
            i: int,
            f: float,
            b: bool,
            items: list,
            d: dict,
        ) -> None:
            pass

        td = multi._tool_definition
        assert td.parameters["s"]["type"] == "string"
        assert td.parameters["i"]["type"] == "integer"
        assert td.parameters["f"]["type"] == "number"
        assert td.parameters["b"]["type"] == "boolean"
        assert td.parameters["items"]["type"] == "array"
        assert td.parameters["d"]["type"] == "object"

    def test_default_values(self):
        @tool(description="With defaults")
        async def with_defaults(self, x: int, y: int = 10) -> int:
            return x + y

        td = with_defaults._tool_definition
        assert td.parameters["x"].get("required") is True
        assert td.parameters["y"].get("default") == 10
        assert "required" not in td.parameters["y"]

    def test_self_excluded(self):
        @tool(description="Test")
        async def method(self) -> None:
            pass

        td = method._tool_definition
        assert "self" not in td.parameters
        assert len(td.parameters) == 0

    def test_approval_and_risk(self):
        @tool(description="Risky", requires_approval=True, risk_level="high")
        async def risky(self) -> None:
            pass

        td = risky._tool_definition
        assert td.requires_approval is True
        assert td.risk_level == "high"

    def test_runtime_metadata(self):
        @tool(
            description="Read config",
            permissions=["read_fs"],
            execution_target="local",
            tags=["config", "safe-read"],
        )
        async def read_config(self, path: str) -> str:
            return path

        td = read_config._tool_definition

        assert td.permissions == ["read_fs"]
        assert td.execution_target == "local"
        assert td.tags == ["config", "safe-read"]

    def test_unannotated_defaults_to_string(self):
        @tool(description="No annotation")
        async def no_ann(self, x) -> None:
            pass

        td = no_ann._tool_definition
        assert td.parameters["x"]["type"] == "string"

    @pytest.mark.asyncio
    async def test_wrapper_is_callable(self):
        """The decorated function should still be callable."""

        @tool(description="Callable")
        async def echo(self, msg: str) -> str:
            return msg

        # Call without self (standalone test)
        result = await echo(None, msg="hi")
        assert result == "hi"

    def test_preserves_function_name(self):
        @tool(description="Named")
        async def specific_name(self) -> None:
            pass

        assert specific_name.__name__ == "specific_name"


# ======================================================================
# WairuPlugin tests
# ======================================================================


class TestWairuPlugin:
    """Tests for the WairuPlugin base class."""

    @pytest.mark.asyncio
    async def test_initialize_and_tools(self):
        plugin = SamplePlugin()
        await plugin.initialize()
        assert plugin._initialized is True

        tools = plugin.get_tools()
        assert len(tools) == 3
        names = {t.name for t in tools}
        assert names == {"greet", "add", "danger"}

    def test_handler_and_policy_are_local_to_each_plugin_instance(self):
        first, second = SamplePlugin(), SamplePlugin()
        left = next(t for t in first.get_tools() if t.name == "greet")
        left.requires_approval = True
        left.tags.append("private-role")
        right = next(t for t in second.get_tools() if t.name == "greet")
        assert left.handler.__self__ is first
        assert right.handler.__self__ is second
        assert not right.requires_approval
        assert "private-role" not in right.tags

    @pytest.mark.asyncio
    async def test_tool_discovery_caching(self):
        plugin = SamplePlugin()
        await plugin.initialize()

        tools1 = plugin.get_tools()
        tools2 = plugin.get_tools()
        # Same list object (cached)
        assert tools1 is tools2

    @pytest.mark.asyncio
    async def test_tool_handler_callable(self):
        plugin = SamplePlugin()
        await plugin.initialize()

        greet = next(t for t in plugin.get_tools() if t.name == "greet")
        result = await greet.handler(name="World")
        assert result == "Hello, World!"

    @pytest.mark.asyncio
    async def test_tool_with_default(self):
        plugin = SamplePlugin()
        await plugin.initialize()

        add = next(t for t in plugin.get_tools() if t.name == "add")
        assert add.parameters["b"].get("default") == 0
        result = await add.handler(a=5, b=3)
        assert result == 8

    @pytest.mark.asyncio
    async def test_tool_approval_flag(self):
        plugin = SamplePlugin()
        await plugin.initialize()

        danger = next(t for t in plugin.get_tools() if t.name == "danger")
        assert danger.requires_approval is True
        assert danger.risk_level == "high"

    def test_get_metadata(self):
        plugin = SamplePlugin()
        meta = plugin.get_metadata()
        assert meta.name == "sample"
        assert meta.version == "1.2.3"
        assert meta.author == "Test"
        assert meta.tags == ["test"]

    def test_repr(self):
        plugin = SamplePlugin()
        assert repr(plugin) == "<Plugin sample v1.2.3>"

    def test_config_defaults_to_empty_dict(self):
        plugin = SamplePlugin()
        assert plugin.config == {}

    def test_config_passed_through(self):
        plugin = SamplePlugin(config={"key": "value"})
        assert plugin.config["key"] == "value"

    @pytest.mark.asyncio
    async def test_minimal_plugin_no_tools(self):
        plugin = MinimalPlugin()
        await plugin.initialize()
        assert plugin.get_tools() == []

    @pytest.mark.asyncio
    async def test_default_lifecycle_methods(self):
        """Default on_session_start/end/on_message are no-ops."""
        plugin = MinimalPlugin()
        await plugin.initialize()
        await plugin.on_session_start("s1")
        await plugin.on_session_end("s1")
        result = await plugin.on_message("hello", "s1")
        assert result is None

    @pytest.mark.asyncio
    async def test_default_get_commands(self):
        plugin = MinimalPlugin()
        cmds = await plugin.get_commands()
        assert cmds == {}

    def test_default_heartbeat_tasks(self):
        plugin = MinimalPlugin()
        assert plugin.get_heartbeat_tasks() == []

    @pytest.mark.asyncio
    async def test_shutdown_is_safe(self):
        plugin = SamplePlugin()
        await plugin.initialize()
        await plugin.shutdown()  # Should not raise

    @pytest.mark.asyncio
    async def test_session_aware_plugin(self):
        plugin = SessionAwarePlugin()
        await plugin.initialize()

        await plugin.on_session_start("s1")
        assert plugin.sessions_started == ["s1"]

        result = await plugin.on_message("hello", "s1")
        assert result is None

        result = await plugin.on_message("intercept", "s1")
        assert result == "intercepted!"

        await plugin.on_session_end("s1")
        assert plugin.sessions_ended == ["s1"]


# ======================================================================
# Backwards compatibility
# ======================================================================


class TestBackwardsCompatibility:
    """Ensure PluginBase alias still works."""

    def test_plugin_base_is_wairu_plugin(self):
        assert PluginBase is WairuPlugin

    def test_subclass_of_plugin_base(self):
        class MyPlugin(PluginBase):
            name = "compat"
            version = "1.0"
            description = "compat test"

            async def initialize(self):
                pass

        assert issubclass(MyPlugin, WairuPlugin)


# ======================================================================
# PluginRegistry tests
# ======================================================================


class TestPluginRegistry:
    """Tests for PluginRegistry discovery, loading, and management."""

    @pytest.mark.asyncio
    async def test_discover_builtin(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        assert "shell" in registry
        shell = registry.get("shell")
        assert shell is not None
        assert shell.name == "shell"
        assert registry.is_enabled("shell")

    @pytest.mark.asyncio
    async def test_builtin_tools_discovered(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        tools = registry.get_all_tools()
        tool_names = {t.name for t in tools}
        assert "run_command" in tool_names
        assert "read_file" in tool_names
        assert "write_file" in tool_names

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_enable_disable(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        assert registry.is_enabled("shell")

        registry.disable("shell")
        assert not registry.is_enabled("shell")

        # Disable all remaining builtins to verify empty tools
        for name in list(registry._plugins.keys()):
            registry.disable(name)
        assert registry.get_all_tools() == []  # no enabled plugins

        registry.enable("shell")
        assert registry.is_enabled("shell")
        assert len(registry.get_all_tools()) > 0

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_disable_nonexistent(self):
        registry = PluginRegistry()
        assert registry.disable("nonexistent") is False

    @pytest.mark.asyncio
    async def test_enable_nonexistent(self):
        registry = PluginRegistry()
        assert registry.enable("nonexistent") is False

    @pytest.mark.asyncio
    async def test_get_nonexistent(self):
        registry = PluginRegistry()
        assert registry.get("nonexistent") is None

    @pytest.mark.asyncio
    async def test_get_all(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        all_plugins = registry.get_all()
        assert len(all_plugins) >= 1
        assert any(p.name == "shell" for p in all_plugins)

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_get_all_metadata(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        metadata = registry.get_all_metadata()
        assert len(metadata) >= 1
        assert any(m.name == "shell" for m in metadata)

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_get_enabled_only_returns_enabled(self):
        registry = PluginRegistry()
        await registry.discover_and_load()

        enabled = registry.get_enabled()
        for p in enabled:
            assert registry.is_enabled(p.name)

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_shutdown_clears_state(self):
        registry = PluginRegistry()
        await registry.discover_and_load()
        assert len(registry) > 0

        await registry.shutdown()
        assert len(registry) == 0
        assert registry.get_all() == []

    @pytest.mark.asyncio
    async def test_no_auto_enable(self):
        registry = PluginRegistry(auto_enable_builtin=False)
        await registry.discover_and_load()

        assert "shell" in registry
        assert not registry.is_enabled("shell")
        assert registry.get_all_tools() == []

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_plugin_config_passed(self):
        registry = PluginRegistry(
            plugin_config={"shell": {"timeout": 99}},
        )
        await registry.discover_and_load()

        shell = registry.get("shell")
        assert shell is not None
        assert shell.timeout == 99  # type: ignore[attr-defined]

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_failing_plugin_logged_not_raised(self):
        """A plugin that fails to initialise should not crash the registry."""
        registry = PluginRegistry()

        # Manually load a failing plugin class
        await registry._load_plugin_class(FailingPlugin, source="test")

        # It should not be in the registry
        assert "failing" not in registry

    @pytest.mark.asyncio
    async def test_duplicate_plugin_skipped(self):
        registry = PluginRegistry()
        await registry._load_plugin_class(SamplePlugin, source="test1")
        await registry._load_plugin_class(SamplePlugin, source="test2")

        # Only one instance
        assert len([p for p in registry.get_all() if p.name == "sample"]) == 1

    @pytest.mark.asyncio
    async def test_session_notifications(self):
        registry = PluginRegistry(auto_enable_builtin=False)
        await registry._load_plugin_class(SessionAwarePlugin, source="test")
        registry.enable("session_aware")

        await registry.notify_session_start("sess-1")
        plugin = registry.get("session_aware")
        assert isinstance(plugin, SessionAwarePlugin)
        assert "sess-1" in plugin.sessions_started

        await registry.notify_session_end("sess-1")
        assert "sess-1" in plugin.sessions_ended

        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_user_plugins_dir_missing(self):
        """Non-existent user plugin dir should not raise."""
        registry = PluginRegistry(
            user_plugin_dir=Path("/nonexistent/path/wairu_plugins"),
            auto_enable_builtin=False,
        )
        await registry.discover_and_load()
        # No crash — just no user plugins
        await registry.shutdown()

    @pytest.mark.asyncio
    async def test_user_plugins_loaded(self):
        """Test loading plugins from a user directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "my_plugin"
            plugin_dir.mkdir()
            init_file = plugin_dir / "__init__.py"
            init_file.write_text(
                "from wairu.plugins.base import WairuPlugin, tool\n"
                "\n"
                "class MyUserPlugin(WairuPlugin):\n"
                '    name = "my_user"\n'
                '    version = "0.1.0"\n'
                '    description = "User plugin"\n'
                "\n"
                "    async def initialize(self):\n"
                "        self._initialized = True\n"
                "\n"
                '    @tool(description="User tool")\n'
                "    async def user_tool(self, x: str) -> str:\n"
                "        return x\n"
            )

            registry = PluginRegistry(
                user_plugin_dir=Path(tmpdir),
                auto_enable_builtin=False,
            )
            await registry.discover_and_load()

            assert "my_user" in registry
            plugin = registry.get("my_user")
            assert plugin is not None
            tools = plugin.get_tools()
            assert len(tools) == 1
            assert tools[0].name == "user_tool"

            await registry.shutdown()

    def test_repr(self):
        registry = PluginRegistry()
        assert "loaded=0" in repr(registry)
        assert "enabled=0" in repr(registry)

    def test_len(self):
        registry = PluginRegistry()
        assert len(registry) == 0

    def test_contains(self):
        registry = PluginRegistry()
        assert "shell" not in registry


# ======================================================================
# ShellPlugin tests
# ======================================================================


class TestShellPlugin:
    """Tests for the built-in ShellPlugin."""

    @pytest.fixture
    async def shell(self):
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin()
        await plugin.initialize()
        return plugin

    @pytest.mark.asyncio
    async def test_initialize(self, shell):
        assert shell._initialized is True
        assert shell.timeout == 30
        assert shell.max_output == 50_000

    @pytest.mark.asyncio
    async def test_tools_discovered(self, shell):
        tools = shell.get_tools()
        names = {t.name for t in tools}
        assert names == {"run_command", "read_file", "write_file"}

    @pytest.mark.asyncio
    async def test_run_command_echo(self, shell):
        result = await shell.run_command(command="echo hello")
        assert result["returncode"] == 0
        assert "hello" in result["stdout"]
        assert result["timed_out"] is False

    @pytest.mark.asyncio
    async def test_run_command_timeout(self, shell):
        result = await shell.run_command(command="sleep 10", timeout=1)
        assert result["timed_out"] is True
        assert result["returncode"] == -1

    @pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and flock")
    @pytest.mark.parametrize("stop", ["cancel", "timeout"])
    async def test_stopping_command_releases_descendant_lock(self, shell, tmp_path, stop):
        import fcntl

        ready = tmp_path / "ready"
        lock_path = tmp_path / "held"
        child = (
            "import fcntl, sys, time; from pathlib import Path; "
            "lock = open(sys.argv[1], 'w'); fcntl.flock(lock, fcntl.LOCK_EX); "
            "print('child started', flush=True); Path(sys.argv[2]).touch(); time.sleep(10)"
        )
        command = shlex.join([sys.executable, "-c", child, str(lock_path), str(ready)]) + " & wait"
        task = asyncio.create_task(shell.run_command(command, timeout=2 if stop == "timeout" else 20))
        async with asyncio.timeout(4):
            while not ready.exists():  # noqa: ASYNC110 - the child signals via filesystem
                await asyncio.sleep(0.01)
            if stop == "timeout":
                result = await task
                assert result["timed_out"] and result["stdout"] == "child started\n"
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            with lock_path.open("r") as probe:
                while True:
                    try:
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(0.01)

    async def test_caps_are_per_stream_and_count_characters(self, shell):
        shell.max_output = 4
        script = (
            "import sys; "
            "sys.stdout.buffer.write(('é' * 2000000).encode()); "
            "sys.stderr.buffer.write(b'1234' + b'5' * 2000000)"
        )
        result = await shell.run_command(shlex.join([sys.executable, "-c", script]))
        assert result["returncode"] == 0
        assert result["stdout"] == "éééé\n... (truncated at 4 chars)"
        assert result["stderr"] == "1234\n... (truncated at 4 chars)"

    async def test_native_output_tail_preserves_exit_and_streams(self, shell):
        shell.max_output = 16
        script = (
            "import sys; sys.stdout.buffer.write('old\\r\\nﬁrst\\r\\n😀last'.encode()); "
            "sys.stderr.write('earlier\\nerror\\n'); sys.exit(7)"
        )
        result = await shell.run_command(shlex.join([sys.executable, "-c", script]), output_tail_lines=1)
        assert result["returncode"] == 7 and result["timed_out"] is False
        assert result["stdout"] == "... (11 chars omitted) ...\n😀last"
        assert result["stderr"] == "... (8 chars omitted) ...\nerror\n"
        with pytest.raises(ValueError, match="output_tail_lines"):
            await shell.run_command("exit 0", output_tail_lines=True)

    @pytest.mark.parametrize(("limit", "expected"), [
        (12, "ab😀cdefgh�Z"),
        (8, "ab\n... (3 chars omitted) ...\nefgh�Z"),
        (1, "... (10 chars omitted) ...\nZ"),
        (0, "... (11 chars omitted) ..."),
    ])
    def test_shell_excerpt_counts_decoded_characters_across_pipe_reads(self, limit, expected):
        from wairu.sessions.local_process import _OutputPreview

        data = "ab😀cdefgh".encode()
        capture = _OutputPreview(limit, excerpt=True)
        capture.append(data[:4])
        capture.append(data[4:] + b"\xff")
        capture.append(b"Z")

        assert capture.finish() == expected
        assert capture.truncated is (limit < 11)

    async def test_spill_retains_64_mib_before_the_display_cap(self, shell, tmp_path):
        from wairu.plugins.builtin.shell import shell_output_sink
        from wairu.sessions.tool_artifacts import STREAM_LIMIT, ShellOutputSpill, read_artifact

        shell.max_output = 32
        script = (
            "import sys; out = sys.stdout.buffer; "
            "n = 1024 * 1024; block = b'x' * n; "
            "out.write(b'head'); [out.write(block) for _ in range(63)]; "
            "out.write(block[:-9]); out.write(b'\\xfftail'); out.flush(); "
            "sys.stderr.write('early error\\n' + 'z' * 120 + '\\nlate error'); sys.exit(3)"
        )
        directory = tmp_path / "tool-output" / "turn"
        with ShellOutputSpill(directory) as spill:
            token = shell_output_sink.set(spill)
            try:
                result = await shell.run_command(shlex.join([sys.executable, "-c", script]))
            finally:
                shell_output_sink.reset(token)

        assert result["returncode"] == 3 and len(result["stdout"]) < 80
        stdout, stderr = (result["output_artifacts"][name] for name in ("stdout", "stderr"))
        assert stdout["observed_bytes"] == stdout["retained_bytes"] == STREAM_LIMIT
        assert stdout["head"].startswith("head") and stdout["tail"].endswith("�tail")
        assert read_artifact(directory, stdout, STREAM_LIMIT - 5, 16) == b"\xfftail"
        assert read_artifact(directory, stderr, 0, 16).startswith(b"early error\n")
        assert not list(directory.glob("*.part"))

    def test_spill_reports_quota_gap_and_expires_reads(self, tmp_path, monkeypatch):
        from wairu.sessions import tool_artifacts as artifacts

        monkeypatch.setattr(artifacts, "TURN_LIMIT", 8)
        directory = tmp_path / "tool-output" / "turn"
        with artifacts.ShellOutputSpill(directory) as spill:
            spill.append(1, b"abcdefghijk")
            spill.append(2, b"error")
            records = spill._publish((True, True))
        assert records["stdout"]["gap"] == "quota"
        assert records["stdout"]["retained_bytes"] == 8
        assert records["stdout"]["observed_bytes"] == 11
        assert records["stderr"]["gap"] == "quota" and "artifact_id" not in records["stderr"]
        assert artifacts.read_artifact(directory, records["stdout"], 4, 16) == b"efgh"
        with pytest.raises(ValueError, match="outside the retained stream"):
            artifacts.read_artifact(directory, records["stdout"], 8, 16)
        monkeypatch.setattr(artifacts.time, "time", lambda: records["stdout"]["expires_at"])
        with pytest.raises(ValueError, match="expired"):
            artifacts.read_artifact(directory, records["stdout"], 0, 16)
        with artifacts.ShellOutputSpill(directory):
            assert not list(directory.glob("*.bin"))

    @pytest.mark.asyncio
    async def test_run_command_blocked(self, shell):
        from wairu.sessions.tool_outcomes import shell_result_summary

        result = await shell.run_command(command="echo 'rm -rf /'")
        assert result["returncode"] == -1
        assert "Blocked" in result["stderr"]
        assert shell_result_summary("run_command", {"success": True, "result": result}) == {"state": "blocked"}

    @pytest.mark.asyncio
    async def test_run_command_without_an_exit_receipt(self, shell, monkeypatch):
        from wairu.sessions.tool_outcomes import shell_result_summary

        async def fail(*_args, **_kwargs):
            raise OSError("Fixture process unavailable")

        monkeypatch.setattr("wairu.plugins.builtin.shell.run_local_command", fail)
        result = await shell.run_command(command="echo hello")
        assert shell_result_summary("run_command", {"success": True, "result": result}) == {"state": "unconfirmed"}

    @pytest.mark.asyncio
    async def test_run_command_nonzero_exit(self, shell):
        result = await shell.run_command(command="exit 42")
        assert result["returncode"] == 42

    @pytest.mark.asyncio
    async def test_read_file(self, shell):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("file content here")
            f.flush()
            path = f.name

        try:
            result = await shell.read_file(path=path)
            assert "content" in result
            assert result["content"] == "file content here"
            assert result["size"] > 0
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_read_file_not_found(self, shell):
        result = await shell.read_file(path="/nonexistent/file.txt")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_read_file_directory(self, shell):
        result = await shell.read_file(path="/tmp")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_write_file(self, shell):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "output.txt")
            result = await shell.write_file(path=path, content="test content")
            assert result["written"] is True
            assert Path(path).read_text() == "test content"  # noqa: ASYNC240

    @pytest.mark.asyncio
    async def test_write_file_creates_dirs(self, shell):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "sub", "dir", "file.txt")
            result = await shell.write_file(path=path, content="nested")
            assert result["written"] is True
            assert Path(path).read_text() == "nested"  # noqa: ASYNC240

    @pytest.mark.asyncio
    async def test_read_file_allowed_dirs(self):
        """File reads outside allowed_dirs should be rejected."""
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin(config={"allowed_dirs": ["/tmp/allowed_only"]})
        await plugin.initialize()

        result = await plugin.read_file(path="/etc/passwd")
        assert "error" in result
        assert "outside allowed" in result["error"]

    @pytest.mark.asyncio
    async def test_write_file_allowed_dirs(self):
        """File writes outside allowed_dirs should be rejected."""
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin(config={"allowed_dirs": ["/tmp/allowed_only"]})
        await plugin.initialize()

        result = await plugin.write_file(path="/tmp/not_allowed/file.txt", content="x")
        assert "error" in result
        assert "outside allowed" in result["error"]

    @pytest.mark.asyncio
    async def test_tool_approval_flags(self, shell):
        tools = shell.get_tools()
        tool_map = {t.name: t for t in tools}

        assert tool_map["run_command"].requires_approval is True
        assert tool_map["run_command"].risk_level == "high"
        assert "A03:2021-Injection" in tool_map["run_command"].owasp

        assert tool_map["read_file"].requires_approval is False
        assert tool_map["read_file"].risk_level == "low"
        assert "A01:2021-Broken Access Control" in tool_map["read_file"].owasp

        assert tool_map["write_file"].requires_approval is True
        assert tool_map["write_file"].risk_level == "medium"
        assert "A04:2021-Insecure Design" in tool_map["write_file"].owasp

    @pytest.mark.asyncio
    async def test_custom_config(self):
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin(config={"timeout": 99, "max_output": 100})
        await plugin.initialize()
        assert plugin.timeout == 99
        assert plugin.max_output == 100


# ======================================================================
# Plugin CLI command tests
# ======================================================================


class TestPluginCommand:
    """Tests for the wairu plugin CLI command."""

    @pytest.mark.asyncio
    async def test_list_plugins(self):
        """plugin_command('list') should not raise."""
        from wairu.cli.commands.plugin import _list_plugins

        # Just verify it runs without error
        await _list_plugins(config=None)

    @pytest.mark.asyncio
    async def test_plugin_info_shell(self):
        """plugin_command('info', 'shell') should not raise."""
        from wairu.cli.commands.plugin import _plugin_info

        await _plugin_info("shell", config=None)

    @pytest.mark.asyncio
    async def test_plugin_info_nonexistent(self):
        """plugin_command('info', 'nonexistent') should not raise."""
        from wairu.cli.commands.plugin import _plugin_info

        await _plugin_info("nonexistent", config=None)

    @pytest.mark.asyncio
    async def test_enable_disable(self):
        from wairu.cli.commands.plugin import _disable_plugin, _enable_plugin

        await _disable_plugin("shell", config=None)
        await _enable_plugin("shell", config=None)
