"""Host research requires an explicit Swarm tool grant and a pinned policy."""

from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.builtin.web import WebPlugin
from wairu.plugins.registry import configure_host_research


@pytest.mark.asyncio
async def test_swarm_host_research_policy_is_opt_in_and_tracks_drift(tmp_path):
    web = WebPlugin({})
    await web.initialize()
    config = {
        "wairu": {"research": {"host_store_dir": str(tmp_path)}},
        "research": {"fetch": {"allowed_hosts": ["a.example"], "max_bytes": 2000}},
    }
    assert configure_host_research(web, config, "session-a")
    names = {"web_search", "web_fetch", "research_collect", "research_report", "research_quote"}
    parent = SimpleNamespace(
        list_tool_entries=lambda: [
            (tool, None) for tool in web.get_tools() if tool.name in names
        ],
        tool_allowlist=names,
    )
    ordinary = SubagentsPlugin({})
    await ordinary.initialize()
    ordinary.configure_parent(dispatcher=parent)
    scoped, policy = ordinary.review_scope()
    assert scoped == [] and "research" not in policy

    granted = SubagentsPlugin({"research_tools": sorted(names)})
    await granted.initialize()
    granted.configure_parent(dispatcher=parent)
    scoped, policy = granted.review_scope()
    assert {tool.name for tool, _ in scoped} == names
    assert policy["readers"] == {}
    assert policy["research"]["tools"] == sorted(names)
    assert len(policy["research"]["fingerprint"]) == 64

    revised = WebPlugin({})
    await revised.initialize()
    try:
        config["research"]["fetch"]["max_bytes"] = 1000
        assert configure_host_research(revised, config, "session-a")
        parent.list_tool_entries = lambda: [(tool, None) for tool in revised.get_tools() if tool.name in names]
        _, current = granted.review_scope()
        assert current["research"]["fingerprint"] != policy["research"]["fingerprint"]
        parent.tool_allowlist = {"web_fetch"}
        with pytest.raises(ValueError, match="outside the parent scope"):
            granted.review_scope()
    finally:
        await revised.shutdown()
        await web.shutdown()
