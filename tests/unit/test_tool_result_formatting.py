# tests/unit/test_tool_result_formatting.py
"""
Tests for format_tool_results_as_message and _format_result_value.

The tool result formatter must produce clear, unambiguous text that
even small language models (e.g. Qwen3:4b) can parse correctly.
Key requirements:
  - stdout/stderr from commands are presented as plain text, not JSON
  - File content is extracted and shown directly
  - Error results are clearly labeled
  - The continuation prompt is always appended
"""

from __future__ import annotations

import json

from wairu.sessions.tool_dispatch import (
    _format_result_value,
    default_tool_results_continuation,
    format_tool_results_as_message,
)

# =========================================================================
# _format_result_value
# =========================================================================


class TestFormatResultValue:
    """Test the low-level result formatter."""

    def test_command_result_with_stdout(self):
        """run_command result with stdout should show plain text output."""
        result = {
            "returncode": 0,
            "stdout": "total 48\ndrwxr-xr-x 2 user user 4096 Feb 10 main.py\n",
            "stderr": "",
            "timed_out": False,
        }
        formatted = _format_result_value("run_command", result)

        assert "Exit code: 0" in formatted
        assert "--- stdout ---" in formatted
        assert "total 48" in formatted
        assert "main.py" in formatted
        # Should NOT contain JSON artifacts
        assert '"returncode"' not in formatted
        assert '"stdout"' not in formatted

    def test_command_result_with_stderr(self):
        """stderr should be shown when present."""
        result = {
            "returncode": 1,
            "stdout": "",
            "stderr": "ls: cannot access '/nope': No such file or directory",
            "timed_out": False,
        }
        formatted = _format_result_value("run_command", result)

        assert "Exit code: 1" in formatted
        assert "(no stdout output)" in formatted
        assert "--- stderr ---" in formatted
        assert "No such file or directory" in formatted

    def test_command_result_timed_out(self):
        """Timeout warning should be included."""
        result = {
            "returncode": -1,
            "stdout": "",
            "stderr": "Command timed out after 30s",
            "timed_out": True,
        }
        formatted = _format_result_value("run_command", result)

        assert "WARNING: Command timed out" in formatted

    def test_command_result_empty_stdout_stderr(self):
        """Both empty: should show '(no stdout output)'."""
        result = {
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
        }
        formatted = _format_result_value("run_command", result)

        assert "(no stdout output)" in formatted
        assert "Exit code: 0" in formatted

    def test_structured_streams_keep_the_complete_result(self):
        result = {"stdout": ["first", "second"], "stderr": {"warnings": []}, "content": "summary", "returncode": 0}
        assert json.loads(_format_result_value("extension__report", result)) == result

    def test_file_result_with_content(self):
        """read_file result should extract content directly."""
        result = {
            "content": "#!/usr/bin/env python3\nprint('hello')\n",
            "size": 42,
        }
        formatted = _format_result_value("read_file", result)

        assert "File size: 42 bytes" in formatted
        assert "--- content ---" in formatted
        assert "print('hello')" in formatted

    def test_generic_dict_result(self):
        """Dict without stdout/stderr/content falls back to JSON."""
        result = {"written": True, "size": 128, "path": "/tmp/out.txt"}
        formatted = _format_result_value("write_file", result)

        # Should be JSON-formatted
        parsed = json.loads(formatted)
        assert parsed["written"] is True
        assert parsed["size"] == 128

    def test_list_result(self):
        """List results should be JSON-formatted."""
        result = ["item1", "item2", "item3"]
        formatted = _format_result_value("some_tool", result)

        parsed = json.loads(formatted)
        assert parsed == ["item1", "item2", "item3"]

    def test_string_result(self):
        """Plain string result."""
        formatted = _format_result_value("some_tool", "Operation completed")
        assert formatted == "Operation completed"

    def test_none_result(self):
        """None result should show placeholder."""
        formatted = _format_result_value("some_tool", None)
        assert formatted == "(no output)"


# =========================================================================
# format_tool_results_as_message
# =========================================================================


class TestFormatToolResultsAsMessage:
    """Test the top-level message formatter."""

    def test_single_successful_command(self):
        """Successful run_command should produce clear delimited output."""
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": True,
                "result": {
                    "returncode": 0,
                    "stdout": "file1.py\nfile2.py\n",
                    "stderr": "",
                    "timed_out": False,
                },
            }
        ]
        msg = format_tool_results_as_message(
            results, continuation=default_tool_results_continuation()
        )

        assert "=== run_command executed successfully ===" in msg
        assert "file1.py" in msg
        assert "file2.py" in msg
        assert "=== end of run_command output ===" in msg
        assert "GOAL_COMPLETE" in msg  # continuation prompt

    def test_single_failed_tool(self):
        """Failed tool should show error clearly."""
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": False,
                "result": None,
                "error": "Tool execution denied — awaiting user approval",
            }
        ]
        msg = format_tool_results_as_message(results)

        assert "=== run_command FAILED ===" in msg
        assert "awaiting user approval" in msg

    def test_multiple_tool_results(self):
        """Multiple results should be clearly separated."""
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": True,
                "result": {
                    "returncode": 0,
                    "stdout": "main.py\n",
                    "stderr": "",
                    "timed_out": False,
                },
            },
            {
                "tool_name": "read_file",
                "call_id": "call_1",
                "success": True,
                "result": {
                    "content": "# Main module\nimport os\n",
                    "size": 25,
                },
            },
        ]
        msg = format_tool_results_as_message(results)

        # Both tools' output should be present
        assert "=== run_command executed successfully ===" in msg
        assert "main.py" in msg
        assert "=== read_file executed successfully ===" in msg
        assert "import os" in msg

    def test_threaded_continuation_lands_at_the_end(self):
        """The caller-threaded continuation must be appended verbatim (W2:
        the formatter no longer hard-appends a fly-flavored constant — the
        dispatcher threads its ONE resolved continuation to both paths)."""
        continuation = default_tool_results_continuation()
        msg = format_tool_results_as_message([], continuation=continuation)
        assert msg.endswith(continuation)
        assert "GOAL_COMPLETE" in msg
        assert "NEEDS_ESCALATION" in msg

    def test_no_continuation_by_default(self):
        """Bare formatting appends nothing when no continuation is given."""
        assert format_tool_results_as_message([]) == ""
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": True,
                "result": {"returncode": 0, "stdout": "x", "stderr": ""},
            }
        ]
        msg = format_tool_results_as_message(results)
        assert "GOAL_COMPLETE" not in msg
        assert msg.rstrip() == msg  # no dangling separator

    def test_no_nested_json_for_commands(self):
        """Command results must NOT contain nested JSON keys.

        Regression: small models (Qwen3:4b) failed to parse nested
        JSON and hallucinated about "status": "success" and empty
        "result" fields when the actual stdout was buried in JSON.
        """
        results = [
            {
                "tool_name": "run_command",
                "call_id": "call_0",
                "success": True,
                "result": {
                    "returncode": 0,
                    "stdout": "total 16\n-rw-r--r-- 1 user user 1234 README.md\n",
                    "stderr": "",
                    "timed_out": False,
                },
            }
        ]
        msg = format_tool_results_as_message(results)

        # These JSON artifacts should NOT appear
        assert '"returncode"' not in msg
        assert '"stdout"' not in msg
        assert '"stderr"' not in msg
        assert '"timed_out"' not in msg
        # But the actual content should
        assert "README.md" in msg
        assert "Exit code: 0" in msg
