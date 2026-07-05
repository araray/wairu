# src/wairu/plugins/sources.py
"""
Tool Sources — the unified tool bus abstraction (PR-1).

A :class:`ToolSource` is anything that can *list* agent-callable tools as
:class:`~wairu.plugins.base.ToolDefinition` objects and *execute* one of
them by name.  The :class:`~wairu.sessions.tool_dispatch.ToolDispatcher`
consumes a list of sources, so plugin-registry tools, MCP-backed tools,
grimoire rune-backed tools, and subagent tools all flow through one path
with uniform ``risk_level`` / ``requires_approval`` semantics and a single
approval/hook interception point.

:class:`RegistryToolSource` is the canonical implementation: it adapts the
existing :class:`~wairu.plugins.registry.PluginRegistry` (whose public API
is unchanged) to the protocol.

Example::

    registry = PluginRegistry()
    await registry.discover_and_load()

    source = RegistryToolSource(registry)
    dispatcher = ToolDispatcher(llmcore, session_id, sources=[source])
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from wairu.plugins.base import ToolDefinition
    from wairu.plugins.registry import PluginRegistry

logger = logging.getLogger(__name__)


@runtime_checkable
class ToolSource(Protocol):
    """A provider of agent-callable tools for the unified tool bus.

    Implementations expose their tools as plain
    :class:`~wairu.plugins.base.ToolDefinition` objects — the same shape
    the plugin registry produces — so ``risk_level`` and
    ``requires_approval`` semantics apply identically regardless of where
    a tool comes from (plugin, MCP server, grimoire rune, subagent, ...).

    Implementations may additionally expose a ``name`` attribute used in
    log messages; it is optional and not part of the protocol.
    """

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Return the tool definitions currently offered by this source.

        Called on every dispatch turn, so a source may grow or shrink its
        tool set dynamically (e.g. after an MCP server reconnect).
        """
        ...

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute the named tool with the given keyword arguments.

        Args:
            tool_name: Name of one of this source's tools.
            arguments: Keyword arguments parsed from the LLM's tool call.

        Returns:
            The tool's result value (any JSON-serialisable shape).

        Raises:
            LookupError: If ``tool_name`` is not offered by this source.
            Exception: Whatever the underlying tool handler raises; the
                dispatcher converts exceptions into error result dicts
                (retrying transient ones per its retry policy).
        """
        ...


class RegistryToolSource:
    """Adapts a :class:`~wairu.plugins.registry.PluginRegistry` to
    :class:`ToolSource`.

    Listing delegates to :meth:`PluginRegistry.get_all_tools` (enabled
    plugins only), so runtime ``enable()`` / ``disable()`` calls on the
    registry are reflected on the next dispatch turn.  Execution resolves
    the tool by name at call time and awaits its bound handler.

    Args:
        registry: The plugin registry to expose on the tool bus.
    """

    name = "plugin-registry"

    def __init__(self, registry: PluginRegistry) -> None:
        self._registry = registry

    @property
    def registry(self) -> PluginRegistry:
        """The wrapped plugin registry."""
        return self._registry

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Collect tools from all enabled plugins in the registry."""
        return self._registry.get_all_tools()

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute a registry tool by name.

        Args:
            tool_name: Name of a tool from an enabled plugin.
            arguments: Keyword arguments for the tool handler.

        Returns:
            The handler's result.

        Raises:
            LookupError: If no enabled plugin offers ``tool_name``.
        """
        for tool_def in self._registry.get_all_tools():
            if tool_def.name == tool_name:
                return await tool_def.handler(**arguments)
        raise LookupError(f"Tool {tool_name!r} not found in plugin registry")

    def __repr__(self) -> str:
        return f"<RegistryToolSource registry={self._registry!r}>"


__all__ = ["RegistryToolSource", "ToolSource"]
