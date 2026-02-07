# src/wairu/plugins/__init__.py
"""
Wairu Plugins Module.

Provides the plugin system for extending Wairu functionality.
Plugins can add new commands, tools, and integrations.

Public API::

    from wairu.plugins import WairuPlugin, tool, ToolDefinition
    from wairu.plugins import PluginRegistry
"""

from wairu.plugins.base import (
    PluginBase,
    PluginMetadata,
    ToolDefinition,
    WairuPlugin,
    tool,
)
from wairu.plugins.registry import PluginRegistry

__all__ = [
    "PluginBase",
    "PluginMetadata",
    "PluginRegistry",
    "ToolDefinition",
    "WairuPlugin",
    "tool",
]
