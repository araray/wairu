"""Check discovery and replay under a finite tool schema budget."""

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.sessions.approval_policy import build_approval_callback
from wairu.sessions.deferred_tools import (
    DeferredTools, compact_tool_annotations_from_config, compact_tool_descriptions, exact_tool_search_from_config,
)
from wairu.sessions.tool_dispatch import ToolDispatcher


def test_schema_recovery_removes_annotations_without_changing_validation():
    from llmcore.models import Tool

    parameters = {
        "type": "object", "required": ["description"], "additionalProperties": False,
        "properties": {
            "description": {"type": "string", "description": "The label for this record", "maxLength": 40},
            "mode": {"enum": ["verify", "inspect"], "default": "verify"},
        },
    }
    original = Tool(name="test_schema", description="Record a label. Keep it brief.", parameters=parameters)
    [projected] = compact_tool_descriptions([original])
    assert projected.name == original.name and projected.description == "Record a label."
    assert projected.parameters == {**parameters, "properties": {
        "description": {"type": "string", "maxLength": 40}, "mode": parameters["properties"]["mode"],
    }}
    assert original.parameters == parameters
    assert compact_tool_descriptions([projected]) == [projected]
    assert compact_tool_annotations_from_config({}) is True
    assert compact_tool_annotations_from_config({"compact_tool_annotations": False}) is False
    with pytest.raises(ValueError, match="must be a boolean"):
        compact_tool_annotations_from_config({"compact_tool_annotations": "false"})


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


async def test_exact_name_batch_respects_order_budget_and_grants():
    async def handle():
        return {}

    sizes = {"read_saved_text": 1, "read_file": 2, "read_file_lines": 2, "patch_file": 1, "blocked": 1}
    definitions = [ToolDefinition(name, "Read a file or modify a file.", {}, handle) for name in sizes]
    allowed = set(sizes) - {"blocked"}

    def fits(names):
        return sum(sizes[name] for name in names) <= 3

    catalog = DeferredTools(definitions, allowed.__contains__, fits=fits, exact_names=True)
    assert (await catalog.search(query="read_file"))["active"] == ["read_file"]
    result = await catalog.search(names=["read_file_lines", "patch_file", "read_file", "blocked", "unknown"])
    assert result["active"] == ["read_file_lines", "patch_file"]
    assert [row["name"] for row in result["matches"]] == result["active"]
    assert result["over_budget"] == ["read_file"]
    assert result["unavailable"] == ["blocked", "unknown"]
    assert catalog.active_definitions() == []
    restored = DeferredTools(definitions, allowed.__contains__, fits=fits, exact_names=True)
    assert restored.observe([{"tool_name": "find_tools", "success": True, "result": result}])
    assert [tool.name for tool in restored.active_definitions()] == result["active"]
    allowed.remove("patch_file")
    assert [tool.name for tool in restored.active_definitions()] == ["read_file_lines"]

    for names in ([], ["read_file"] * 2, [str(index) for index in range(6)], ["read file"]):
        with pytest.raises(ValueError, match="distinct exact tool names"):
            await catalog.search(names=names)
    with pytest.raises(ValueError, match="either query"):
        await catalog.search(query="read_file", names=["read_file"])
    with pytest.raises(ValueError, match="Provide a tool discovery query"):
        await catalog.search()
    legacy = DeferredTools(definitions, allowed.__contains__, fits=fits)
    assert legacy.definition().parameters["required"] == ["query"]
    with pytest.raises(ValueError, match="enabled exact names"):
        await legacy.search(names=["read_file"])

    assert exact_tool_search_from_config({}) is False
    assert exact_tool_search_from_config({"tool_search_exact_names": True}) is True
    with pytest.raises(ValueError, match="must be a boolean"):
        exact_tool_search_from_config({"tool_search_exact_names": "true"})
