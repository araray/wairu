# src/wairu/plugins/__init__.py
"""
Wairu Plugins Module

Provides the plugin system for extending Wairu functionality.
Plugins can add new commands, tools, and integrations.
"""

from wairu.plugins.base import PluginBase, PluginMetadata

__all__ = ["PluginBase", "PluginMetadata"]
