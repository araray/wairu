"""Check discovery and replay under a finite tool schema budget."""

from wairu.plugins.base import ToolDefinition
from wairu.sessions.deferred_tools import DeferredTools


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
