# src/wairu/plugins/base.py
"""
Wairu Plugin Base

Base class and protocol for Wairu plugins.
All plugins must inherit from PluginBase and implement the required methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class PluginMetadata:
    """
    Plugin metadata.

    Contains information about the plugin for registration and display.
    """

    name: str
    version: str
    description: str
    author: str = ""
    url: str = ""
    requires: list[str] = field(default_factory=list)


class PluginBase(ABC):
    """
    Base class for Wairu plugins.

    Plugins extend Wairu with additional commands, tools, and integrations.
    Each plugin must implement the required abstract methods.

    Example:
        class MyPlugin(PluginBase):
            @property
            def metadata(self) -> PluginMetadata:
                return PluginMetadata(
                    name="my-plugin",
                    version="1.0.0",
                    description="My awesome plugin",
                )

            async def initialize(self) -> None:
                # Setup code
                pass

            async def shutdown(self) -> None:
                # Cleanup code
                pass
    """

    @property
    @abstractmethod
    def metadata(self) -> PluginMetadata:
        """
        Get plugin metadata.

        Returns:
            PluginMetadata instance with plugin information
        """
        pass

    @abstractmethod
    async def initialize(self) -> None:
        """
        Initialize the plugin.

        Called when the plugin is loaded. Setup any required resources,
        register commands, etc.
        """
        pass

    @abstractmethod
    async def shutdown(self) -> None:
        """
        Shutdown the plugin.

        Called when the plugin is being unloaded. Cleanup any resources,
        save state, etc.
        """
        pass

    async def on_session_start(self, session_id: str) -> None:
        """
        Called when a session starts.

        Override to perform session-specific initialization.

        Args:
            session_id: The session identifier
        """
        pass

    async def on_session_end(self, session_id: str) -> None:
        """
        Called when a session ends.

        Override to perform session-specific cleanup.

        Args:
            session_id: The session identifier
        """
        pass

    async def on_message(self, message: str, session_id: str) -> Optional[str]:
        """
        Called when a user message is received.

        Override to intercept or process messages. Return a string
        to provide a response, or None to let normal processing continue.

        Args:
            message: The user's message
            session_id: The session identifier

        Returns:
            Optional response string
        """
        return None

    async def get_tools(self) -> list[dict[str, Any]]:
        """
        Get tools provided by this plugin.

        Override to register tools that can be used by the agent.

        Returns:
            List of tool definitions
        """
        return []

    async def get_commands(self) -> dict[str, Any]:
        """
        Get REPL commands provided by this plugin.

        Override to register custom REPL commands.

        Returns:
            Dictionary mapping command names to handlers
        """
        return {}


__all__ = ["PluginBase", "PluginMetadata"]
