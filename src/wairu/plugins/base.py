# src/wairu/plugins/base.py
"""
Plugin Base Class for Wairu.

All plugins must inherit from WairuPlugin and implement the required methods.
Provides the ``@tool`` decorator for registering plugin tools that the agent
can invoke, and the ``ToolDefinition`` dataclass describing each tool.

Example plugin::

    from wairu.plugins import WairuPlugin, tool

    class MyPlugin(WairuPlugin):
        name = "my_plugin"
        version = "1.0.0"
        description = "Does cool things"

        async def initialize(self):
            pass

        @tool(description="Do something cool")
        async def do_something(self, input: str) -> str:
            return f"Did something with: {input}"
"""

from __future__ import annotations

import functools
import inspect
import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """Definition of a plugin tool.

    Attributes:
        name: Tool name (derived from the decorated method).
        description: Human-readable description for the agent.
        parameters: Mapping of parameter name -> schema dict
            (keys: ``type``, optionally ``default``, ``required``).
        handler: The bound method that executes the tool.
        requires_approval: Whether HITL approval is needed before execution.
        risk_level: Risk classification -- ``"low"``, ``"medium"``, or ``"high"``.
        idempotent: Whether re-executing the tool with the same arguments is
            safe (no duplicated side effects).  Only idempotent tools are
            retried on transient failures (R-1); the default is ``False`` so
            side-effecting handlers are never silently re-executed.
        owasp: Optional OWASP category tags related to the tool's risk surface.
        permissions: Semantic capability permissions such as ``"read_fs"``.
        execution_target: Optional execution locality hint such as ``"local"``
            or ``"remote"``.
        tags: Additional tool-level discovery tags.
        rune_id: Id of the runtime Grimoire rune this tool registered as
            (W3, stamped by the
            :class:`~wairu.plugins.rune_catalog.RuneCatalog`); ``None``
            until cataloged or when rune registration is disabled.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    requires_approval: bool = False
    risk_level: str = "low"
    idempotent: bool = False
    owasp: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    execution_target: str | None = None
    tags: list[str] = field(default_factory=list)
    rune_id: str | None = None
    exclusive: bool = False  # Must occupy its entire provider tool-call round.


@dataclass
class PluginMetadata:
    """Plugin metadata for registration and display.

    Attributes:
        name: Unique plugin identifier.
        version: SemVer version string.
        description: Short human-readable summary.
        author: Author name or organisation.
        homepage: URL of the plugin homepage / repo.
        dependencies: List of pip package names required by the plugin.
        tags: Categorical tags for discovery (e.g. ``["shell", "filesystem"]``).
    """

    name: str
    version: str
    description: str
    author: str = ""
    homepage: str = ""
    dependencies: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------

# Type -> JSON Schema type name mapping used by ``@tool``.
_PYTHON_TYPE_TO_JSON: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

# String annotation → built-in type mapping (for ``from __future__ import annotations``).
_STRING_TO_TYPE: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
}


def _resolve_type_hints(func: Callable[..., Any]) -> dict[str, type]:
    """Resolve type hints for *func*, handling string annotations.

    Falls back to manual string-to-type mapping when
    ``typing.get_type_hints`` cannot resolve in the function's globals.
    """
    import typing

    try:
        return typing.get_type_hints(func)
    except Exception:
        # Manual fallback for common built-in types.
        hints: dict[str, type] = {}
        sig = inspect.signature(func)
        for pname, param in sig.parameters.items():
            ann = param.annotation
            if isinstance(ann, str) and ann in _STRING_TO_TYPE:
                hints[pname] = _STRING_TO_TYPE[ann]
        return hints


def tool(
    description: str,
    requires_approval: bool = False,
    risk_level: str = "low",
    idempotent: bool = False,
    owasp: list[str] | None = None,
    permissions: list[str] | None = None,
    execution_target: str | None = None,
    tags: list[str] | None = None,
) -> Callable[..., Any]:
    """Decorator to mark a plugin method as an agent-callable tool.

    Introspects the decorated function's signature to build a
    ``ToolDefinition`` automatically.  The definition is attached to the
    wrapper as ``_tool_definition`` and is discovered by
    :meth:`WairuPlugin._discover_tools`.

    Args:
        description: Tool description shown to the agent.
        requires_approval: Whether HITL approval is needed.
        risk_level: Risk level -- ``"low"``, ``"medium"``, or ``"high"``.
        idempotent: Whether the tool is safe to re-execute on transient
            failures (read-only / no duplicated side effects).  Defaults to
            ``False``: non-idempotent tools are never retried.
        owasp: Optional OWASP category tags related to the tool's risk surface.
        permissions: Semantic capability permissions such as ``"read_fs"``.
        execution_target: Optional execution locality hint such as ``"local"``
            or ``"remote"``.
        tags: Additional tool-level discovery tags.

    Example::

        @tool(
            description="Search for files in the codebase",
            risk_level="low",
        )
        async def search_files(self, query: str, limit: int = 10) -> list[str]:
            ...
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        # Extract parameters from the function signature.
        sig = inspect.signature(func)
        parameters: dict[str, Any] = {}

        # Resolve string annotations (from __future__ import annotations).
        try:
            hints = _resolve_type_hints(func)
        except Exception:
            hints = {}

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            # Prefer resolved hint, fall back to raw annotation.
            annotation = hints.get(param_name, param.annotation)

            param_info: dict[str, Any] = {"type": _PYTHON_TYPE_TO_JSON.get(annotation, "string")}
            if annotation not in _PYTHON_TYPE_TO_JSON and annotation is not inspect.Parameter.empty:
                # Parameterized containers and unions need their nested schema.
                from pydantic import PydanticSchemaGenerationError, TypeAdapter

                try:
                    param_info = TypeAdapter(annotation).json_schema()
                except (PydanticSchemaGenerationError, TypeError, NameError):
                    pass

            if param.default != inspect.Parameter.empty:
                param_info["default"] = param.default
            else:
                param_info["required"] = True

            parameters[param_name] = param_info

        # Build and attach the tool definition.
        tool_def = ToolDefinition(
            name=func.__name__,
            description=description,
            parameters=parameters,
            handler=func,
            requires_approval=requires_approval,
            risk_level=risk_level,
            idempotent=idempotent,
            owasp=list(owasp or []),
            permissions=list(permissions or []),
            execution_target=execution_target,
            tags=list(tags or []),
        )

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **kwargs)

        wrapper._tool_definition = tool_def  # type: ignore[attr-defined]
        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# WairuPlugin base class
# ---------------------------------------------------------------------------


class WairuPlugin(ABC):
    """Base class for Wairu plugins.

    Plugins extend Wairu's capabilities by providing:

    * **Tools** that the agent can invoke (registered via ``@tool``).
    * **Heartbeat tasks** for periodic background operations.
    * **REPL commands** for interactive use.
    * **Configuration** via the ``config`` dict passed at construction.

    Lifecycle:
        1. ``__init__(config)`` -- created by the plugin loader.
        2. ``initialize()``    -- async setup (connect to services, etc.).
        3. ``get_tools()``     -- called to register tools with the agent.
        4. *(plugin is used)*
        5. ``shutdown()``      -- async cleanup.

    Subclasses **must** override the class attributes ``name``, ``version``,
    and ``description``, and implement :meth:`initialize`.

    Example::

        class WeatherPlugin(WairuPlugin):
            name = "weather"
            version = "1.0.0"
            description = "Get weather information"

            async def initialize(self):
                self.api_key = self.config.get("api_key")

            @tool(description="Get current weather for a location")
            async def get_weather(self, location: str) -> dict:
                ...
    """

    # ------------------------------------------------------------------
    # Override these in every subclass
    # ------------------------------------------------------------------
    name: str = "base_plugin"
    version: str = "0.0.0"
    description: str = "Base plugin"
    author: str = ""
    homepage: str = ""
    dependencies: ClassVar[list[str]] = []
    tags: ClassVar[list[str]] = []

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialise the plugin.

        Args:
            config: Plugin-specific configuration (from TOML section
                ``[wairu.plugins.<name>]``).
        """
        self.config: dict[str, Any] = config or {}
        self._tools: list[ToolDefinition] = []
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # Abstract / overridable lifecycle methods
    # ------------------------------------------------------------------

    @abstractmethod
    async def initialize(self) -> None:
        """Initialise the plugin (async setup).

        Called after construction to set up resources, connections, etc.
        Implementations should set ``self._initialized = True`` on success.
        """
        ...

    async def shutdown(self) -> None:
        """Shutdown the plugin.

        Called before the plugin is unloaded.  Override to clean up
        resources (close connections, flush buffers, etc.).
        """
        return None

    async def on_session_start(self, session_id: str) -> None:
        """Called when an autonomous or interactive session starts.

        Args:
            session_id: The session identifier.
        """
        return None

    async def on_session_end(self, session_id: str) -> None:
        """Called when a session ends.

        Args:
            session_id: The session identifier.
        """
        return None

    async def on_message(self, message: str, session_id: str) -> str | None:
        """Called when a user message is received.

        Override to intercept or process messages.  Return a string to
        provide a response, or ``None`` to let normal processing continue.

        Args:
            message: The user's message.
            session_id: The session identifier.

        Returns:
            Optional response string.
        """
        return None

    # ------------------------------------------------------------------
    # Tool discovery
    # ------------------------------------------------------------------

    def get_tools(self) -> list[ToolDefinition]:
        """Get all tools provided by this plugin.

        On first call, discovers methods decorated with ``@tool`` via
        :meth:`_discover_tools` and caches the result.

        Returns:
            List of :class:`ToolDefinition` objects.
        """
        if not self._tools:
            self._tools = self._discover_tools()
        return self._tools

    def _discover_tools(self) -> list[ToolDefinition]:
        """Discover methods decorated with ``@tool``.

        Iterates over all attributes of ``self`` and collects those with
        a ``_tool_definition`` attribute (set by the ``@tool`` decorator).
        Rebinds the handler to ``self`` so it can be called directly.

        Returns:
            List of discovered :class:`ToolDefinition` objects.
        """
        tools: list[ToolDefinition] = []

        for attr_name in dir(self):
            try:
                method = getattr(self, attr_name)
            except Exception:
                continue
            if hasattr(method, "_tool_definition"):
                # The decorator lives on the class. A session owns its handler,
                # mutable schema, and Grimoire policy stamps.
                definition: ToolDefinition = deepcopy(method._tool_definition)
                definition.handler = method
                tools.append(definition)

        return tools

    # ------------------------------------------------------------------
    # Heartbeat tasks
    # ------------------------------------------------------------------

    def get_heartbeat_tasks(self) -> list[Any]:
        """Get heartbeat tasks for this plugin.

        Override to provide periodic tasks that will be scheduled via the
        :class:`~llmcore.autonomous.heartbeat.HeartbeatScheduler`.

        Returns:
            List of HeartbeatTask objects.
        """
        return []

    # ------------------------------------------------------------------
    # REPL commands
    # ------------------------------------------------------------------

    async def get_commands(self) -> dict[str, Any]:
        """Get REPL commands provided by this plugin.

        Override to register custom REPL commands.  Consumed at REPL init by
        :meth:`wairu.repl.commands.REPLCommandHandler.register_plugin_commands`.

        Returns:
            Dictionary mapping command names (without the leading ``/``) to
            either a handler callable (sync or async, taking ``(args)`` or
            ``(session, args)``; returning exactly ``False`` exits the REPL)
            or a full :class:`wairu.repl.commands.CommandSpec` for aliases
            and help text.  Names that collide with existing commands are
            skipped with a warning — builtins always win.
        """
        return {}

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def get_metadata(self) -> PluginMetadata:
        """Build a :class:`PluginMetadata` from the class attributes."""
        return PluginMetadata(
            name=self.name,
            version=self.version,
            description=self.description,
            author=self.author,
            homepage=self.homepage,
            dependencies=self.dependencies,
            tags=self.tags,
        )

    def __repr__(self) -> str:
        return f"<Plugin {self.name} v{self.version}>"


__all__ = [
    "PluginBase",  # backwards compat alias
    "PluginMetadata",
    "ToolDefinition",
    "WairuPlugin",
    "tool",
]

# Backwards-compatibility alias (old name used in tests / early code).
PluginBase = WairuPlugin
