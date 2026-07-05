# tests/unit/test_approval_policy.py
"""Unit tests for the headless approval policy (F11).

Covers ``parse_allowed_tools`` normalisation and the four permission
modes of ``build_approval_callback``.
"""

from __future__ import annotations

from typing import Any

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.sessions.approval_policy import (
    PERMISSION_MODES,
    build_approval_callback,
    parse_allowed_tools,
)


def make_tool(name: str = "run_command", risk_level: str = "high") -> ToolDefinition:
    async def handler(**kwargs: Any) -> str:
        return "ok"

    return ToolDefinition(
        name=name,
        description="test tool",
        parameters={},
        handler=handler,
        requires_approval=True,
        risk_level=risk_level,
    )


class TestParseAllowedTools:
    def test_none_is_empty(self):
        assert parse_allowed_tools(None) == frozenset()

    def test_empty_string_is_empty(self):
        assert parse_allowed_tools("") == frozenset()

    def test_comma_list_with_whitespace_and_blanks(self):
        assert parse_allowed_tools("run_command, write_file ,,web_fetch") == frozenset(
            {"run_command", "write_file", "web_fetch"}
        )

    def test_iterable_input(self):
        assert parse_allowed_tools(["a", " b ", ""]) == frozenset({"a", "b"})


class TestBuildApprovalCallback:
    async def test_default_approves_allowed_tool(self):
        approve = build_approval_callback("default", "run_command")
        assert await approve(make_tool("run_command", risk_level="high"), {}) is True

    async def test_default_approves_low_risk(self):
        approve = build_approval_callback("default")
        assert await approve(make_tool("read_file", risk_level="low"), {}) is True

    async def test_default_denies_high_risk_not_allowed(self):
        approve = build_approval_callback("default", "write_file")
        assert await approve(make_tool("run_command", risk_level="high"), {}) is False

    async def test_allow_low_matches_default_behavior(self):
        approve = build_approval_callback("allow-low", "run_command")
        assert await approve(make_tool("run_command", risk_level="high"), {}) is True
        assert await approve(make_tool("other", risk_level="low"), {}) is True
        assert await approve(make_tool("other", risk_level="medium"), {}) is False

    async def test_deny_all_denies_even_allowed_and_low(self):
        approve = build_approval_callback("deny-all", "run_command")
        assert await approve(make_tool("run_command", risk_level="high"), {}) is False
        assert await approve(make_tool("read_file", risk_level="low"), {}) is False

    async def test_approve_all_approves_everything(self):
        approve = build_approval_callback("approve-all")
        assert await approve(make_tool("run_command", risk_level="high"), {}) is True

    async def test_risk_level_comparison_is_case_insensitive(self):
        approve = build_approval_callback("default")
        assert await approve(make_tool("read_file", risk_level="LOW"), {}) is True

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="permission mode"):
            build_approval_callback("yolo")

    def test_all_documented_modes_build(self):
        for mode in PERMISSION_MODES:
            assert build_approval_callback(mode) is not None
