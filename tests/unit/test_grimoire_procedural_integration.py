from __future__ import annotations

from types import SimpleNamespace

import pytest

from wairu.integrations.grimoire_procedural import (
    GrimoireProceduralSelectionConfig,
    GrimoireProceduralSelector,
)
from wairu.plugins.base import ToolDefinition


class FakeGrimoire:
    def __init__(self) -> None:
        self.spell_calls = []
        self.tool_calls = []

    async def find_by_intent(self, query: str, **kwargs):
        self.spell_calls.append((query, kwargs))
        spell = SimpleNamespace(
            id="engineering/root_cause",
            name="Root Cause",
            version="1.0.0",
            description="Analyze a bug and isolate causes",
            tags=["engineering"],
            suggests_runes=["wairu/plugins/shell/read_file"],
            required_variables=lambda: {"symptom": object()},
        )
        return [
            SimpleNamespace(
                spell=spell,
                score=0.72,
                highlight="Analyze defects and produce a root cause report",
            )
        ]

    async def find_tools_by_intent(self, query: str, **kwargs):
        self.tool_calls.append((query, kwargs))
        return [
            SimpleNamespace(
                rune=SimpleNamespace(
                    id="wairu/plugins/shell/read_file",
                    name="shell.read_file",
                    description="Read a file",
                    tags=["wairu", "plugin", "runtime"],
                    risk_level=SimpleNamespace(value="low"),
                    permissions=[SimpleNamespace(value="read_fs")],
                    requires_approval=False,
                    mappings={"wairu.tool": "read_file"},
                ),
                command=SimpleNamespace(
                    name="read_file",
                    summary="Read a file from the workspace",
                    risk_level=None,
                    requires_approval=False,
                    execution_target="local",
                ),
                score=0.91,
                highlight="Read local project files",
            ),
            SimpleNamespace(
                rune=SimpleNamespace(
                    id="wairu/plugins/stale/delete_file",
                    name="stale.delete_file",
                    description="Delete a file",
                    tags=["wairu", "plugin", "runtime"],
                    risk_level=SimpleNamespace(value="high"),
                    permissions=[SimpleNamespace(value="write_fs")],
                    requires_approval=True,
                    mappings={"wairu.tool": "delete_file"},
                ),
                command=SimpleNamespace(
                    name="delete_file",
                    summary="Delete a file",
                    risk_level=SimpleNamespace(value="high"),
                    requires_approval=True,
                    execution_target="local",
                ),
                score=0.99,
                highlight="Stale tool that is no longer registered in Wairu",
            ),
        ]


def test_config_from_section_supports_flat_and_nested_keys() -> None:
    config = GrimoireProceduralSelectionConfig.from_section(
        {
            "procedural_top_k": "3",
            "procedural_include_tools": False,
            "procedural": {
                "include_spells": False,
                "max_tool_risk": "medium",
                "tags": ["runtime"],
            },
        }
    )

    assert config.top_k == 3
    assert config.include_spells is False
    assert config.include_tools is False
    assert config.max_tool_risk == "medium"
    assert config.tags == ["runtime"]


@pytest.mark.asyncio
async def test_selector_filters_tool_matches_to_enabled_wairu_inventory() -> None:
    async def read_file(path: str) -> str:
        return path

    registry = SimpleNamespace(
        get_all_tools=lambda: [
            ToolDefinition(
                name="read_file",
                description="Read file",
                parameters={"path": {"type": "string", "required": True}},
                handler=read_file,
            )
        ]
    )
    grimoire = FakeGrimoire()
    selector = GrimoireProceduralSelector(
        grimoire,
        plugin_registry=registry,
        config=GrimoireProceduralSelectionConfig(
            top_k=2,
            tags=["runtime"],
            max_tool_risk="medium",
            include_requires_approval=False,
        ),
    )

    selection = await selector.select_for_goal("inspect a bug in local files")

    assert [spell.spell_id for spell in selection.spells] == ["engineering/root_cause"]
    assert [tool.tool_name for tool in selection.tools] == ["read_file"]
    assert selection.tools[0].available_in_wairu is True
    assert selection.tools[0].risk_level == "low"
    assert grimoire.tool_calls == [
        (
            "inspect a bug in local files",
            {
                "top_k": 6,
                "tags": ["runtime"],
                "max_risk": "medium",
                "include_requires_approval": False,
            },
        )
    ]

    prompt_context = selector.format_prompt_context(selection)

    assert "Grimoire Procedural Hints" in prompt_context
    assert "engineering/root_cause" in prompt_context
    assert "read_file via wairu/plugins/shell/read_file::read_file" in prompt_context
    assert "execute actions through the available Wairu tools" in prompt_context
