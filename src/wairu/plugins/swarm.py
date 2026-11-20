"""Operator-enabled local review swarms for the lite tool dispatcher."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from wairu.plugins.base import ToolDefinition

if TYPE_CHECKING:
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.sessions.tool_dispatch import ToolDispatcher


MAX_MEMBERS = 128
ITEM = "{{item}}"


def expand_swarm_prompts(description: str, prompt_template: str, items: list[str]) -> list[str]:
    """Validate the whole new-member batch before admitting its first worker."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a nonempty string")
    if not isinstance(prompt_template, str) or ITEM not in prompt_template:
        raise ValueError("prompt_template must contain {{item}}")
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_MEMBERS:
        raise ValueError(f"items must contain 2 to {MAX_MEMBERS} entries")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError("each item must be a nonempty string")
    prompts = [prompt_template.replace(ITEM, item) for item in items]
    if len({prompt.strip() for prompt in prompts}) != len(prompts):
        raise ValueError("expanded worker prompts must be distinct")
    return prompts


class LocalSwarm:
    """A dynamic ToolSource owned by a single interactive lite session."""

    name = "subagents"

    def __init__(self, dispatcher: ToolDispatcher, plugin: SubagentsPlugin) -> None:
        self.dispatcher = dispatcher
        self.plugin = plugin
        self._enabled_for: str | None = None
        self._running = False
        self._tool = ToolDefinition(
            name="agent_swarm",
            description=(
                "Give independent code reviews to read-only workers. Send this call alone. "
                "Replace {{item}} in the shared prompt with each item. Results follow item order."
            ),
            parameters={
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "prompt_template", "items"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "prompt_template": {"type": "string", "pattern": r"\{\{item\}\}"},
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": MAX_MEMBERS,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
            handler=self.run,
            requires_approval=True,
            risk_level="high",
            exclusive=True,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled_for is not None and self._enabled_for == self.dispatcher.session_id

    def set_enabled(self, enabled: bool) -> None:
        self._enabled_for = self.dispatcher.session_id if enabled else None

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return [self._tool] if self.enabled else []

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name != self._tool.name:
            raise LookupError("Unknown swarm tool")
        return await self.run(**arguments)

    async def run(self, description: str, prompt_template: str, items: list[str]) -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "Enable this session's swarm with /swarm on."}
        try:
            prompts = expand_swarm_prompts(description, prompt_template, items)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if self._running:
            return {"ok": False, "error": "A swarm is already running in this session."}
        self._running = True
        try:
            return await asyncio.wait_for(
                self.plugin.review_items(description, items, prompts), timeout=7200
            )
        except asyncio.TimeoutError:
            return {"ok": False, "error": "Swarm reached its two-hour deadline."}
        finally:
            self._running = False
