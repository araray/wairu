# tests/unit/test_stream_renderer.py
"""
Unit tests for the F2 streaming REPL surface:

- StreamRenderer: rich.Live incremental renderer (token accumulation,
  pause/resume, tool-activity lines).
- format_tool_activity_line: one-line tool-activity formatting.
- REPLSession callback routing: dispatcher on_token / on_tool_activity
  reach the active renderer; approval prompts pause the live region.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from wairu.tui.components import StreamRenderer, format_tool_activity_line


class TestFormatToolActivityLine:
    def test_start_line_shows_call_shape(self):
        line = format_tool_activity_line("read_file", {"path": "src/x.py"}, "start")
        assert "⚒" in line
        assert "read_file" in line
        assert "src/x.py · running" in line

    def test_long_arguments_truncated(self):
        line = format_tool_activity_line("read_file", {"path": "x" * 500 + ".py"}, "start")
        assert "…" in line and ".py · running" in line
        assert len(line) < 200

    def test_success_renders_nothing(self):
        assert format_tool_activity_line("t", {}, "success") is None

    def test_error_and_denied_lines(self):
        assert "failed" in format_tool_activity_line("t", {}, "error")
        assert "denied" in format_tool_activity_line("t", {}, "denied")

    def test_shell_exit_and_timeout_stay_visible(self):
        assert "exit 0" in format_tool_activity_line("run_command", {"exit_code": 0}, "success")
        timeout = format_tool_activity_line("run_command", {"exit_code": -9, "timed_out": True}, "error")
        assert "timed out (exit -9)" in timeout

    def test_markup_in_arguments_is_escaped(self):
        from rich.text import Text

        line = format_tool_activity_line("read_file", {"path": "src/[red].py"}, "start")
        assert "src/[red].py" in Text.from_markup(line).plain

    def test_live_label_reveals_only_safe_fields_and_trusted_observations(self, tmp_path, monkeypatch):
        from rich.text import Text

        from wairu.sessions.tool_outcomes import ObservedToolArguments

        monkeypatch.chdir(tmp_path)
        start = format_tool_activity_line("read_file_lines", {"path": str(tmp_path / "src/demo.py"), "offset": 12}, "start")
        assert "src/demo.py · from line 12 · running" in start and str(tmp_path) not in start
        observed = ObservedToolArguments({"path": "src/demo.py"}, 18_200_000, {"lines": ["private content", "next line"]})
        observed.result_sequence = 9
        result = format_tool_activity_line("read_file_lines", observed, "success")
        assert "2 lines · 18.2 ms · receipt #9" in result and "private content" not in result
        busy = ObservedToolArguments({"path": "src/demo.py"}, 4_000_000, {"error": "private error detail"},
                                     error_code="directory_busy")
        result = format_tool_activity_line("write_file", busy, "error")
        assert "directory busy · wait for the other writer" in result and "private error detail" not in result
        command = format_tool_activity_line("run_command", {"command": "validate --token example-private"}, "start")
        assert "validate" not in command and "example-private" not in command
        token = "sk-fixture_PRIVATEkey1234"
        line = format_tool_activity_line("read_file", {"path": f"secrets/{token}.txt"}, "start")
        assert "[REDACTED].txt" in Text.from_markup(line).plain and token not in line
        unknown = format_tool_activity_line("mcp_tool", {"url": "https://private.fixture/", "elapsed_ns": 1000}, "start")
        assert "private.fixture" not in unknown and " ms" not in unknown


class TestStreamRenderer:
    def test_tokens_accumulate(self):
        r = StreamRenderer()
        r.on_token("Hel")
        r.on_token("lo")
        assert r.text == "Hello"

    def test_lifecycle_without_terminal(self):
        """start/update/pause/resume/stop run headless without crashing."""
        r = StreamRenderer()
        r.start()
        r.on_token("chunk ")
        r.tool_activity("read_file", {"path": "a"}, "start")
        r.pause()
        r.resume()
        r.on_token("two")
        r.stop()
        assert r.text == "chunk two"

    def test_stop_is_idempotent(self):
        r = StreamRenderer()
        r.start()
        r.stop()
        r.stop()

    def test_resume_without_pause_is_noop(self):
        r = StreamRenderer()
        r.resume()
        assert r._live is None

    def test_render_spinner_before_first_token_text_after(self):
        from rich.spinner import Spinner
        from rich.text import Text

        r = StreamRenderer()
        assert isinstance(r._render(), Spinner)
        r.on_token("hi")
        rendered = r._render()
        assert isinstance(rendered, Text)
        assert rendered.plain == "hi"


class TestREPLSessionStreamingWiring:
    @pytest.fixture
    def session(self):
        from wairu.repl.session import REPLSession

        return REPLSession(session_id="stream-test", enable_tui=True)

    def test_on_stream_token_routes_to_active_renderer(self, session):
        renderer = MagicMock()
        session._stream_renderer = renderer
        session._on_stream_token("abc")
        renderer.on_token.assert_called_once_with("abc")

    def test_on_stream_token_without_renderer_is_noop(self, session):
        session._stream_renderer = None
        session._on_stream_token("abc")  # must not raise

    def test_on_tool_activity_routes_to_renderer(self, session):
        renderer = MagicMock()
        session._stream_renderer = renderer
        session._on_tool_activity("read_file", {"path": "x"}, "start")
        renderer.tool_activity.assert_called_once_with("read_file", {"path": "x"}, "start")

    def test_on_tool_activity_without_renderer_prints_line(self, session, capsys):
        session._stream_renderer = None
        session._on_tool_activity("read_file", {"path": "x"}, "start")
        assert "read_file" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_approval_pauses_and_resumes_renderer(self, session):
        renderer = MagicMock()
        session._stream_renderer = renderer
        session._prompt_session = MagicMock()
        session._prompt_session.prompt_async = AsyncMock(return_value="y")
        tool = MagicMock()
        tool.name = "run_command"
        tool.risk_level = "high"

        approved = await session._repl_approve_tool(tool, {"command": "ls"})

        assert approved is True
        renderer.pause.assert_called_once()
        renderer.resume.assert_called_once()

    @pytest.mark.asyncio
    async def test_chat_clears_renderer_reference(self, session):
        """After a TUI turn the renderer reference is cleared even on success."""
        session._run_cognitive_cycle = AsyncMock(return_value="answer")
        await session._chat("hi")
        assert session._stream_renderer is None

    @pytest.mark.asyncio
    async def test_chat_clears_renderer_reference_on_error(self, session):
        session._run_cognitive_cycle = AsyncMock(side_effect=RuntimeError("boom"))
        await session._chat("hi")  # error is displayed, not raised
        assert session._stream_renderer is None
