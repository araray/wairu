"""Session inspection reads existing definitions and explicit readiness evidence."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from wairu.plugins.base import ToolDefinition
from wairu.plugins.mcp_bridge import MCPServerConfig, MCPToolSource
from wairu.plugins.rune_catalog import RuneCatalog
from wairu.repl.tool_inventory import inspect_sources, inventory_report
from wairu.sessions.tool_dispatch import ToolDispatcher


def test_inventory_reports_the_effective_policy_without_registering_or_loading(monkeypatch):
    local = ToolDefinition("local_read", "Read this file", {}, AsyncMock(), permissions=["read_fs"])
    remote = ToolDefinition("indexed__lookup", "Lookup a path in the index", {}, AsyncMock())
    source = MCPToolSource(MCPServerConfig("indexed", transport="http", url="https://unused.example", deferred=True))
    start = Mock(side_effect=AssertionError("Inspection must never connect"))
    monkeypatch.setattr(source, "get_tool_definitions", start)
    monkeypatch.setattr(source, "cached_tool_definitions", lambda: [remote])
    catalog = RuneCatalog(None, register_runes=False, tool_policy={
        "indexed__lookup": {"risk_level": "high", "requires_approval": True},
    })
    dispatcher = ToolDispatcher(None, "thread", tools=[local], sources=[source], coding_loop=True, rune_catalog=catalog)
    session = SimpleNamespace(_tool_dispatcher=dispatcher, _llmcore=None)
    tools, omissions = dispatcher.inspect_tool_catalog()
    assert omissions == []
    assert [(row["name"], row["exposure"]) for row in tools] == [
        ("indexed__lookup", "on demand"), ("local_read", "eligible"),
    ]
    explanation = inventory_report(session, "explain indexed__lookup")
    assert "Source · mcp:indexed" in explanation and "Approval policy · ask" in explanation
    assert "Risk · high" in explanation and "Lookup a path in the index" in explanation
    assert not remote.requires_approval and remote.risk_level == "low" and catalog.entries == {}
    assert "indexed__lookup" in inventory_report(session, "search index path")
    dispatcher.set_tool_allowlist({"local_read"})
    assert "indexed__lookup" not in inventory_report(session, "")
    assert "indexed__lookup · mcp:indexed · persona blocked" in inventory_report(session, "all")
    start.assert_not_called()


def test_source_readiness_keeps_configuration_backend_and_authentication_separate(tmp_path, monkeypatch):
    import sys

    missing = str(tmp_path / "missing-mcp-executable")
    configs = [
        MCPServerConfig("disabled", command=missing, enabled=False),
        MCPServerConfig("missing", command=missing),
        MCPServerConfig("cold", command=sys.executable, env={"TOKEN": "synthetic-marker"}, args=["another-marker"]),
        MCPServerConfig("http", transport="http", url="https://unused.example/path?token=endpoint-marker"),
    ]
    live = [MCPToolSource(c) for c in configs if c.enabled]
    monkeypatch.setattr(live[-1], "health", lambda: {"reason": "authentication_required", "state": "failed"})
    resolve = Mock(return_value=SimpleNamespace(provider="deepseek", model="known"))
    card = SimpleNamespace(capabilities=SimpleNamespace(function_calling=True))
    plugin = SimpleNamespace(name="media", config={"enabled": False})
    session = SimpleNamespace(
        _mcp_server_configs=configs, _mcp_sources=live,
        _plugin_registry=SimpleNamespace(get_all=lambda: [plugin], is_enabled=lambda name: True),
        _llmcore=SimpleNamespace(preview_chat_target=resolve, get_model_card=lambda *_: card),
        provider="reviewer", model="known",
    )
    rows = {row.name: row for row in inspect_sources(session, [])}
    assert rows["mcp:disabled"].profile == "disabled" and rows["mcp:disabled"].backend == "off in profile"
    assert rows["mcp:missing"].profile == "enabled" and rows["mcp:missing"].backend == "executable unavailable"
    assert rows["mcp:cold"].backend == "not started" and rows["mcp:cold"].authentication == "not observed"
    assert rows["mcp:http"].authentication == "rejected by server"
    assert rows["media"].build == "bundled" and rows["media"].profile == "disabled"
    report = inventory_report(session, "sources mcp:cold")
    assert "Session route · reviewer:known · model card declares tool calling" in report
    assert "marker" not in report and missing not in report
    resolve.assert_called_once_with("reviewer:known")
