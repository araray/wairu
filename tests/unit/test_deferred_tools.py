"""Check discovery and replay under a finite tool schema budget."""

from wairu.plugins.base import ToolDefinition
from wairu.sessions.approval_policy import build_approval_callback
from wairu.sessions.deferred_tools import DeferredTools
from wairu.sessions.tool_dispatch import ToolDispatcher


async def test_selection_admits_only_fitting_tools_and_replays_the_exact_active_set():
    async def handle():
        return {}

    sizes = {"alpha": 2, "beta": 2, "tiny": 1, "oversized": 4}
    definitions = [ToolDefinition(name=name, description=name, parameters={}, handler=handle) for name in sizes]
    allowed = set(sizes)

    def fits(names):
        return sum(sizes[name] for name in names) <= 3

    catalog = DeferredTools(definitions, allowed.__contains__, fits=fits)

    async def search(name):
        result = {"tool_name": "find_tools", "success": True, "result": await catalog.search(name)}
        assert catalog.observe([result])
        return result

    assert (await search("alpha"))["result"]["active"] == ["alpha"]
    assert (await search("tiny"))["result"]["active"] == ["alpha", "tiny"]
    assert (await search("beta"))["result"]["active"] == ["tiny", "beta"]
    refused = await search("oversized")
    assert refused["result"] == {"matches": [], "active": ["tiny", "beta"], "over_budget": ["oversized"]}

    restored = DeferredTools(definitions, allowed.__contains__, fits=fits)
    assert restored.observe([refused])
    assert [tool.name for tool in restored.active_definitions()] == ["tiny", "beta"]
    allowed.remove("beta")
    assert [tool.name for tool in restored.active_definitions()] == ["tiny"]
    assert (await restored.search("beta"))["matches"] == []


async def test_headless_tool_discovery_cannot_restore_a_tool_without_approval():
    async def handle():
        return {}

    reader = ToolDefinition("inspect_example", "Inspect a local example", {}, handle)
    writer = ToolDefinition("write_example", "Write a local example", {}, handle,
                            requires_approval=True, risk_level="medium")
    approval = build_approval_callback()
    dispatcher = ToolDispatcher(object(), "test", coding_loop=True, tool_catalog_permission=approval.can_advertise)
    deferred = dispatcher._deferred_catalog([(reader, None), (writer, None)], 3, schema_budget=2048)
    assert deferred is not None
    assert "write_example" not in deferred.definitions
    assert "write_example" not in {row["name"] for row in (await deferred.search("write_example"))["matches"]}
    assert [row["name"] for row in (await deferred.search("inspect_example"))["matches"]] == ["inspect_example"]
