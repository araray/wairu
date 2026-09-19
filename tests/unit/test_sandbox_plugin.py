# tests/unit/test_sandbox_plugin.py
"""
Unit tests for LLMCoreSandboxPlugin (Tier 2, item 7).

End-to-end sandbox execution needs a Docker/VM backend and is not exercised
here; these tests cover the bridge's wiring: opt-in gating, tool advertising,
delegation to llmcore's execute_* functions, and graceful degradation.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from wairu.plugins.builtin.sandbox import LLMCoreSandboxPlugin


@pytest.mark.asyncio
async def test_disabled_by_default_advertises_no_tools():
    plugin = LLMCoreSandboxPlugin()
    await plugin.initialize()
    assert plugin._active is False
    assert plugin.get_tools() == []


@pytest.mark.asyncio
async def test_tools_return_error_when_inactive():
    plugin = LLMCoreSandboxPlugin()
    await plugin.initialize()
    result = await plugin.sandbox_shell("ls")
    assert "error" in result


@pytest.mark.asyncio
async def test_active_shell_delegates_to_llmcore(monkeypatch):
    plugin = LLMCoreSandboxPlugin()
    plugin._active = True
    plugin._default_timeout = 60

    exec_shell = AsyncMock(return_value="file1\nfile2")
    monkeypatch.setattr("llmcore.agents.sandbox.tools.execute_shell", exec_shell)

    result = await plugin.sandbox_shell("ls")

    exec_shell.assert_awaited_once_with("ls", timeout=60)
    assert result == {"output": "file1\nfile2", "success": True}


@pytest.mark.asyncio
async def test_active_python_delegates_to_llmcore(monkeypatch):
    plugin = LLMCoreSandboxPlugin()
    plugin._active = True
    plugin._default_timeout = 30

    exec_python = AsyncMock(return_value="42")
    monkeypatch.setattr("llmcore.agents.sandbox.tools.execute_python", exec_python)

    result = await plugin.sandbox_python("print(6*7)", timeout=5)

    exec_python.assert_awaited_once_with("print(6*7)", timeout=5)
    assert result == {"output": "42", "success": True}


@pytest.mark.asyncio
async def test_active_shell_reports_backend_error(monkeypatch):
    plugin = LLMCoreSandboxPlugin()
    plugin._active = True
    plugin._default_timeout = 60

    boom = AsyncMock(side_effect=RuntimeError("no container"))
    monkeypatch.setattr("llmcore.agents.sandbox.tools.execute_shell", boom)

    result = await plugin.sandbox_shell("ls")
    assert result["success"] is False
    assert "no container" in result["error"]


@pytest.mark.asyncio
async def test_active_advertises_two_tools():
    plugin = LLMCoreSandboxPlugin()
    plugin._active = True
    names = {t.name for t in plugin.get_tools()}
    assert names == {"sandbox_shell", "sandbox_python"}
    for t in plugin.get_tools():
        assert t.requires_approval is True
        assert t.risk_level == "high"


@pytest.mark.asyncio
async def test_enabled_but_backend_unavailable_degrades(monkeypatch):
    """If bringing up the backend fails, the plugin stays inert (no tools)."""
    import llmcore.agents.sandbox_integration as si

    monkeypatch.setattr(
        si.SandboxIntegration,
        "from_dict",
        classmethod(lambda cls, cfg: (_ for _ in ()).throw(RuntimeError("no docker"))),
    )

    plugin = LLMCoreSandboxPlugin(config={"enabled": True})
    await plugin.initialize()

    assert plugin._active is False
    assert plugin.get_tools() == []
