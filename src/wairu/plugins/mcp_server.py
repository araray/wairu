# src/wairu/plugins/mcp_server.py
"""
MCP server mode (F1) — expose wairu's builtin plugin tools over MCP.

``wairu mcp serve`` (see :mod:`wairu.cli.commands.mcp`) wraps the tools of a
:class:`~wairu.plugins.sources.ToolSource` (normally the plugin registry) in a
:class:`mcp.server.fastmcp.FastMCP` server so that Claude Code and other MCP
clients can list and call them.  Each wairu :class:`~wairu.plugins.base.
ToolDefinition` becomes a FastMCP tool whose call is routed back through the
source's ``execute`` — the same registry/execute path a wairu session uses.

**Security.** Server mode has *no* interactive HITL, so approval prompts
cannot be shown.  By default only read-only tools (``risk_level == "low"``)
are exposed; every mutating / higher-risk tool is withheld unless it is named
explicitly in the ``allow`` set (``--allow`` flag or ``[wairu.mcp.serve]``
``allow`` config).  Withheld tools are reported so the operator can see what
was skipped.

The ``mcp`` SDK is imported lazily inside :func:`build_wairu_mcp_server`; the
caller is responsible for checking availability and choosing the transport.
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from wairu.plugins.base import ToolDefinition

logger = logging.getLogger(__name__)

# Default advertised server name.
DEFAULT_SERVER_NAME = "wairu"

# JSON-schema type name -> Python type used to synthesise a FastMCP-visible
# call signature (FastMCP builds each tool's input schema from the signature).
_JSON_TO_PY: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def tool_is_exposable(tool: ToolDefinition, allow: set[str]) -> bool:
    """Whether ``tool`` may be exposed by ``wairu mcp serve``.

    Read-only tools (``risk_level == "low"``) are exposable by default; any
    other tool must be named explicitly in ``allow`` (bare tool name).

    Args:
        tool: The candidate tool definition.
        allow: Extra tool names cleared for exposure despite their risk.

    Returns:
        True when the tool should be registered on the MCP server.
    """
    if tool.risk_level == "low":
        return True
    return tool.name in allow


def _parameter_specs(
    parameters: Any,
) -> list[tuple[str, type, bool, Any]]:
    """Normalise a ToolDefinition's ``parameters`` to ``(name, type, required,
    default)`` specs.

    Handles both shapes wairu produces: the ``@tool`` decorator's flat
    ``{param: {"type", "default"?, "required"?}}`` map and a full JSON-Schema
    object (``{"type": "object", "properties": {...}, "required": [...]}``,
    e.g. MCP-mapped tools).
    """
    specs: list[tuple[str, type, bool, Any]] = []
    if not isinstance(parameters, dict):
        return specs

    if parameters.get("type") == "object" and isinstance(parameters.get("properties"), dict):
        props = parameters["properties"]
        required = set(parameters.get("required") or [])
        for pname, pinfo in props.items():
            info = pinfo if isinstance(pinfo, dict) else {}
            py_type = _JSON_TO_PY.get(info.get("type"), str)
            is_required = pname in required
            specs.append((pname, py_type, is_required, info.get("default")))
        return specs

    # Decorator param-map style.
    for pname, pinfo in parameters.items():
        info = pinfo if isinstance(pinfo, dict) else {}
        py_type = _JSON_TO_PY.get(info.get("type"), str)
        is_required = bool(info.get("required", False))
        specs.append((pname, py_type, is_required, info.get("default")))
    return specs


def _build_tool_fn(
    tool_name: str,
    parameters: Any,
    execute: Callable[[str, dict[str, Any]], Any],
) -> Callable[..., Any]:
    """Build a FastMCP-registrable async function for one wairu tool.

    The returned coroutine carries a synthesised ``__signature__`` so FastMCP
    can derive the tool's input schema, and forwards its keyword arguments to
    ``execute(tool_name, kwargs)``.
    """
    sig_params: list[inspect.Parameter] = []
    for pname, py_type, is_required, default in _parameter_specs(parameters):
        if is_required:
            sig_params.append(
                inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, annotation=py_type)
            )
        else:
            sig_params.append(
                inspect.Parameter(
                    pname,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=py_type,
                )
            )

    async def _fn(**kwargs: Any) -> Any:
        return await execute(tool_name, kwargs)

    _fn.__signature__ = inspect.Signature(sig_params)  # type: ignore[attr-defined]
    _fn.__name__ = tool_name.replace("-", "_")
    return _fn


def build_wairu_mcp_server(
    source: Any,
    *,
    allow: set[str] | None = None,
    server_name: str = DEFAULT_SERVER_NAME,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> tuple[Any, list[str], list[str]]:
    """Build a :class:`FastMCP` exposing an exposable subset of ``source``'s tools.

    Args:
        source: A :class:`~wairu.plugins.sources.ToolSource` (typically a
            :class:`~wairu.plugins.sources.RegistryToolSource`) whose
            ``get_tool_definitions`` / ``execute`` back the exposed tools.
        allow: Extra tool names cleared for exposure despite risk (see
            :func:`tool_is_exposable`).
        server_name: Advertised MCP server name.
        host: Bind host for the sse / streamable-http transports.
        port: Bind port for the sse / streamable-http transports.

    Returns:
        ``(server, exposed, skipped)`` — the FastMCP instance and the sorted
        names of exposed and withheld tools.

    Raises:
        ImportError: If the ``mcp`` SDK is not installed.
    """
    from mcp.server.fastmcp import FastMCP

    allow = allow or set()
    server = FastMCP(server_name, host=host, port=port)

    exposed: list[str] = []
    skipped: list[str] = []
    for tool in source.get_tool_definitions():
        if not tool_is_exposable(tool, allow):
            skipped.append(tool.name)
            continue
        fn = _build_tool_fn(tool.name, tool.parameters, source.execute)
        server.add_tool(fn, name=tool.name, description=tool.description or tool.name)
        exposed.append(tool.name)

    exposed.sort()
    skipped.sort()
    logger.info(
        "wairu mcp serve: exposing %d tool(s), withholding %d (%s)",
        len(exposed),
        len(skipped),
        ", ".join(skipped) or "none",
    )
    return server, exposed, skipped


__all__ = [
    "DEFAULT_SERVER_NAME",
    "build_wairu_mcp_server",
    "tool_is_exposable",
]
