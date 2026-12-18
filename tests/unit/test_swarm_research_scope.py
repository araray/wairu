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
    assert await configure_host_research(web, config, "session-a")
    names = {"web_search", "web_fetch", "research_collect", "research_report", "research_quote", "research_read"}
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

    revised = WebPlugin({"research_page_max_chars": 128})
    await revised.initialize()
    try:
        assert await configure_host_research(revised, config, "session-a")
        parent.list_tool_entries = lambda: [(tool, None) for tool in revised.get_tools() if tool.name in names]
        assert revised.host_research_fingerprint() == web.host_research_fingerprint()
        _, current = granted.review_scope()
        assert current["research"]["fingerprint"] != policy["research"]["fingerprint"]
        legacy = SubagentsPlugin({"research_tools": ["web_fetch"]})
        await legacy.initialize()
        legacy.configure_parent(dispatcher=parent)
        _, current = legacy.review_scope()
        assert current["research"]["fingerprint"] == web.host_research_fingerprint()
        await revised.shutdown()
        await revised.initialize()
        config["research"]["fetch"]["max_bytes"] = 1000
        assert await configure_host_research(revised, config, "session-a")
        _, current = legacy.review_scope()
        assert current["research"]["fingerprint"] != web.host_research_fingerprint()
        parent.tool_allowlist = {"web_fetch"}
        with pytest.raises(ValueError, match="outside the parent scope"):
            granted.review_scope()
    finally:
        await revised.shutdown()
        await web.shutdown()


async def test_research_claim_and_report_limits_only_change_grants_using_the_tools(tmp_path):
    web = WebPlugin({})
    await web.initialize()
    config = {"wairu": {"research": {"host_store_dir": str(tmp_path)}}}
    assert await configure_host_research(web, config, "session-a")
    names = {"research_read", "research_report_page", "research_claim", "research_read_claim"}
    parent = SimpleNamespace(list_tool_entries=lambda: [(tool, None) for tool in web.get_tools()], tool_allowlist=names)
    page_reader = SubagentsPlugin({"research_tools": ["research_read", "research_report_page"]})
    source_reader = SubagentsPlugin({"research_tools": ["research_read"]})
    claim_writer = SubagentsPlugin({"research_tools": ["research_claim"]})
    claim_reader = SubagentsPlugin({"research_tools": ["research_read_claim"]})
    try:
        for plugin in (page_reader, source_reader, claim_writer, claim_reader):
            await plugin.initialize()
            plugin.configure_parent(dispatcher=parent)
        scoped, initial = page_reader.review_scope()
        _, existing = source_reader.review_scope()
        _, claim_original = claim_writer.review_scope()
        _, original_read = claim_reader.review_scope()
        assert {tool.name for tool, _ in scoped} == {"research_read", "research_report_page"}
        web.research_report_page_bytes = 512
        _, updated = page_reader.review_scope()
        assert updated["research"]["fingerprint"] != initial["research"]["fingerprint"]
        assert claim_writer.review_scope()[1] == claim_original
        _, updated_read = claim_reader.review_scope()
        assert updated_read["research"]["fingerprint"] != original_read["research"]["fingerprint"]
        web.research_max_report_items = 1
        _, updated_items = page_reader.review_scope()
        assert updated_items["research"]["fingerprint"] != updated["research"]["fingerprint"]
        assert source_reader.review_scope()[1] == existing
        _, claim_items = claim_writer.review_scope()
        assert claim_items["research"]["fingerprint"] != claim_original["research"]["fingerprint"]
        web.research_page_max_chars = 128
        _, changed_claim = claim_writer.review_scope()
        assert changed_claim["research"]["fingerprint"] != claim_items["research"]["fingerprint"]
        assert claim_reader.review_scope()[1] == updated_read
    finally:
        await web.shutdown()
