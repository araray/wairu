# src/wairu/plugins/mcp_bridge.py
"""
MCP client bridge (F1) — expose MCP-server tools on the unified tool bus.

:class:`MCPToolSource` implements the PR-1
:class:`~wairu.plugins.sources.ToolSource` protocol for one configured MCP
server.  Three client transports are supported (``transport`` in config):

* ``"stdio"`` (default, unchanged) — the server is launched as a subprocess
  (``command`` / ``args`` / ``env`` from config);
* ``"sse"`` — an already-running server reached over HTTP+SSE at ``url``
  (optional ``headers``);
* ``"http"`` — an already-running server reached over the streamable-HTTP
  transport at ``url`` (optional ``headers``).

In every case the server's tools are listed via the MCP ``list_tools``
request and mapped to wairu
:class:`~wairu.plugins.base.ToolDefinition` objects, and executions go
through the MCP session's ``call_tool``.  Only the transport context manager
differs between transports; the worker-thread / lazy-connect / timeout /
teardown model is identical.

Safety defaults: every MCP tool is ``requires_approval=True`` with
``risk_level="high"`` unless its name (bare or ``<server>__<tool>``
qualified) appears in the server's ``allow`` list, which downgrades it to
auto-approved / risk ``"low"``.  Tools are namespaced ``<server>__<tool>``
to avoid collisions between servers and with plugin tools.

Connection model: **lazy connect on first use**.  Construction never spawns
the server.  The first :meth:`MCPToolSource.get_tool_definitions` (or
:meth:`MCPToolSource.execute`) call connects; a server that fails to start
logs one warning and the source degrades to an empty tool set — never a
crash.  All MCP I/O runs on a dedicated background thread with its own
event loop so the anyio-scoped stdio transport is opened, used, and closed
on a single loop regardless of which asyncio task drives the dispatcher.

The ``mcp`` SDK is imported lazily; when it is not installed a single
warning is emitted and every configured source degrades to no tools
(install with ``pip install "wairu[mcp]"``).

Config (see ``[wairu.mcp.servers.<name>]`` in ``default_config.toml``)::

    [wairu.mcp.servers.semantiscan]
    transport = "stdio"     # "stdio" (default) | "sse" | "http"
    command = "semantiscan-mcp"     # stdio only
    args = []
    env = {}
    enabled = true
    allow = ["search"]      # exempt from approval, risk "low"

    [wairu.mcp.servers.remote]
    transport = "sse"       # or "http"
    url = "https://mcp.example.com/sse"
    headers = { Authorization = "Bearer …" }
    allow = ["search"]
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

from wairu.plugins.base import ToolDefinition

if TYPE_CHECKING:
    import concurrent.futures

logger = logging.getLogger(__name__)

# Separator between the server name and the remote tool name.
TOOL_NAME_SEPARATOR = "__"

# Seconds to wait for a server to spawn + initialize + list tools.
DEFAULT_CONNECT_TIMEOUT = 15.0

# Supported client transports.
TRANSPORTS = ("stdio", "sse", "http")

# Name of the synthetic read-only tool exposed for a server's MCP resources
# when ``expose_resources`` is enabled (qualified as ``<server>__read_resource``).
RESOURCE_TOOL_NAME = "read_resource"

# Emit the "mcp SDK missing" warning only once per process, no matter how
# many servers are configured.
_sdk_warning_emitted = False


def _load_sdk(transport: str = "stdio") -> SimpleNamespace | None:
    """Import the ``mcp`` SDK lazily for the given transport.

    The core ``ClientSession`` is always imported; the transport-specific
    entry point (``stdio_client`` / ``sse_client`` / ``streamablehttp_client``)
    is imported on top so that a server using one transport never requires the
    others' optional dependencies.

    Args:
        transport: One of :data:`TRANSPORTS`.

    Returns:
        A namespace with ``ClientSession`` and the transport's client factory
        (plus ``StdioServerParameters`` / ``get_default_environment`` for
        stdio), or ``None`` (with a single process-wide warning) when the SDK
        or the transport's dependencies are not installed.
    """
    global _sdk_warning_emitted
    try:
        from mcp import ClientSession
    except ImportError:
        if not _sdk_warning_emitted:
            _sdk_warning_emitted = True
            logger.warning(
                "MCP servers are configured but the 'mcp' SDK is not installed — "
                "MCP tools are unavailable. Install with: pip install 'wairu[mcp]'"
            )
        return None

    ns = SimpleNamespace(ClientSession=ClientSession)
    try:
        if transport == "sse":
            from mcp.client.sse import sse_client

            ns.sse_client = sse_client
        elif transport == "http":
            from mcp.client.streamable_http import streamablehttp_client

            ns.streamablehttp_client = streamablehttp_client
        else:  # stdio (default)
            from mcp import StdioServerParameters
            from mcp.client.stdio import get_default_environment, stdio_client

            ns.StdioServerParameters = StdioServerParameters
            ns.stdio_client = stdio_client
            ns.get_default_environment = get_default_environment
    except ImportError as e:
        logger.warning(
            "MCP %r transport is unavailable (%s) — install the 'mcp' extra "
            "for this transport: pip install 'wairu[mcp]'",
            transport,
            e,
        )
        return None
    return ns


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class MCPServerConfig:
    """One ``[wairu.mcp.servers.<name>]`` entry.

    Attributes:
        name: Server name; used as the tool-name prefix (``<name>__<tool>``).
        command: Executable that speaks MCP over stdio (stdio transport only).
        args: Command-line arguments for ``command`` (stdio transport only).
        env: Extra environment variables (merged over the SDK's safe default
            environment; values are stringified). Stdio transport only.
        enabled: Whether the server participates in sessions.
        allow: Tool names (bare ``tool`` or qualified ``<name>__<tool>``)
            exempt from HITL approval — downgraded to ``requires_approval=
            False`` / risk ``"low"``.
        transport: Client transport — ``"stdio"`` (default), ``"sse"`` or
            ``"http"`` (streamable HTTP).
        url: Endpoint URL for the ``sse`` / ``http`` transports.
        headers: Extra HTTP headers for the ``sse`` / ``http`` transports
            (values stringified).
        expose_resources: When true, and the server offers MCP resources, a
            synthetic read-only ``<name>__read_resource`` tool is added so the
            agent can fetch resource contents by URI. Default false.
    """

    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    allow: list[str] = field(default_factory=list)
    transport: str = "stdio"
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    expose_resources: bool = False

    @classmethod
    def from_config(cls, name: str, section: Any) -> MCPServerConfig | None:
        """Build a server config from a TOML section dict.

        Args:
            name: The ``<name>`` key of ``[wairu.mcp.servers.<name>]``.
            section: The section's key/value mapping.

        Returns:
            The parsed config, or ``None`` (with a warning) when the section
            is not a mapping, names an unknown transport, or is missing the
            key its transport requires (``command`` for stdio, ``url`` for
            sse/http).
        """
        if not isinstance(section, dict):
            logger.warning("MCP server %r skipped: config section is not a table", name)
            return None

        raw_transport = section.get("transport", "stdio")
        transport = str(raw_transport).strip().lower() if raw_transport else "stdio"
        if transport not in TRANSPORTS:
            logger.warning(
                "MCP server %r skipped: unknown transport %r (expected one of %s)",
                name,
                transport,
                ", ".join(TRANSPORTS),
            )
            return None

        raw_command = section.get("command")
        command = raw_command.strip() if isinstance(raw_command, str) else ""
        raw_url = section.get("url")
        url = raw_url.strip() if isinstance(raw_url, str) else ""

        if transport == "stdio":
            if not command:
                logger.warning("MCP server %r skipped: missing or empty 'command'", name)
                return None
        else:  # sse / http
            if not url:
                logger.warning(
                    "MCP server %r skipped: %r transport requires a 'url'", name, transport
                )
                return None

        raw_args = section.get("args", [])
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []

        raw_env = section.get("env", {})
        env = (
            {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        )

        raw_headers = section.get("headers", {})
        headers = (
            {str(k): str(v) for k, v in raw_headers.items()}
            if isinstance(raw_headers, dict)
            else {}
        )

        raw_allow = section.get("allow", [])
        allow = [str(t) for t in raw_allow] if isinstance(raw_allow, list) else []

        return cls(
            name=str(name),
            command=command,
            args=args,
            env=env,
            enabled=bool(section.get("enabled", True)),
            allow=allow,
            transport=transport,
            url=url,
            headers=headers,
            expose_resources=bool(section.get("expose_resources", False)),
        )


def load_mcp_server_configs(mcp_section: Any) -> list[MCPServerConfig]:
    """Parse all server configs from a ``[wairu.mcp]`` section dict.

    Args:
        mcp_section: The ``[wairu.mcp]`` mapping (``{"servers": {...}}``).
            Anything malformed yields an empty list — never an exception.

    Returns:
        Parsed configs (enabled and disabled alike) in config order.
    """
    if not isinstance(mcp_section, dict):
        return []
    servers = mcp_section.get("servers", {})
    if not isinstance(servers, dict):
        return []
    configs: list[MCPServerConfig] = []
    for name, section in servers.items():
        parsed = MCPServerConfig.from_config(str(name), section)
        if parsed is not None:
            configs.append(parsed)
    return configs


def load_mcp_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the merged ``[wairu.mcp]`` section from defaults + user config.

    Mirrors the session manager's config layering for the MCP subtree only:
    packaged ``default_config.toml`` first, then the explicit ``config_path``
    (or ``~/.config/wairu/config.toml`` when none is given) merged on top.

    Args:
        config_path: Optional explicit config file (e.g. the CLI ``--config``).

    Returns:
        The ``[wairu.mcp]`` mapping — ``{}`` when absent or unreadable.
    """
    import tomllib

    from wairu.config import get_user_config_path, load_default_config

    def _mcp_section(config: Any) -> dict[str, Any]:
        wairu_cfg = config.get("wairu", {}) if isinstance(config, dict) else {}
        section = wairu_cfg.get("mcp", {}) if isinstance(wairu_cfg, dict) else {}
        return section if isinstance(section, dict) else {}

    merged: dict[str, Any] = {}
    try:
        merged = _mcp_section(load_default_config())
    except Exception as e:
        logger.debug("Default MCP config load skipped: %s", e)

    path = config_path or get_user_config_path()
    try:
        if path and Path(path).exists():
            with Path(path).open("rb") as f:
                overlay = _mcp_section(tomllib.load(f))
            servers = dict(merged.get("servers", {}))
            servers.update(overlay.get("servers", {}))
            merged = {**merged, **overlay}
            if servers:
                merged["servers"] = servers
    except Exception as e:
        logger.warning("MCP config in %s unreadable: %s", path, e)
    return merged


def build_mcp_sources(
    mcp_section: Any,
    *,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
) -> list[MCPToolSource]:
    """Construct one :class:`MCPToolSource` per **enabled** configured server.

    Nothing is spawned or connected here (lazy connect on first use), so
    session startup cost is zero and a broken server config can never crash
    session setup.  Never raises.

    Args:
        mcp_section: The ``[wairu.mcp]`` mapping.
        connect_timeout: Per-server connect timeout in seconds.

    Returns:
        Sources for enabled servers; ``[]`` with zero MCP config.
    """
    sources: list[MCPToolSource] = []
    try:
        for server in load_mcp_server_configs(mcp_section):
            if not server.enabled:
                logger.debug("MCP server %r disabled — skipped", server.name)
                continue
            sources.append(MCPToolSource(server, connect_timeout=connect_timeout))
    except Exception as e:  # defensive: config parsing must never break sessions
        logger.warning("MCP tool sources skipped: %s", e)
        return []
    return sources


# ---------------------------------------------------------------------------
# Schema / result mapping
# ---------------------------------------------------------------------------


def mcp_tool_to_definition(
    server: MCPServerConfig,
    mcp_tool: Any,
    handler: Callable[..., Any],
) -> ToolDefinition:
    """Map one MCP tool to a wairu :class:`~wairu.plugins.base.ToolDefinition`.

    The MCP ``inputSchema`` (a JSON Schema object) is passed through as the
    definition's ``parameters`` — the dispatcher's schema normalisation
    already understands full object schemas.  Approval defaults to required
    with risk ``"high"``; a tool named in the server's ``allow`` list (bare
    or qualified) is downgraded to auto-approved / risk ``"low"``.

    Args:
        server: The owning server's config.
        mcp_tool: An object with ``name`` / ``description`` / ``inputSchema``
            attributes (the SDK's ``mcp.types.Tool``).
        handler: Async fallback handler bound to this tool (used only if the
            definition is executed outside the source path).

    Returns:
        The mapped definition, named ``<server>__<tool>``.
    """
    tool_name = str(mcp_tool.name)
    qualified = f"{server.name}{TOOL_NAME_SEPARATOR}{tool_name}"
    allowed = tool_name in server.allow or qualified in server.allow

    schema = getattr(mcp_tool, "inputSchema", None)
    parameters: dict[str, Any] = (
        dict(schema) if isinstance(schema, dict) else {"type": "object", "properties": {}}
    )

    description = getattr(mcp_tool, "description", None) or ""
    if not description:
        description = f"Tool {tool_name!r} from MCP server {server.name!r}"

    return ToolDefinition(
        name=qualified,
        description=str(description),
        parameters=parameters,
        handler=handler,
        requires_approval=not allowed,
        risk_level="low" if allowed else "high",
        idempotent=False,
        execution_target="mcp",
        tags=["mcp", server.name],
    )


def call_result_to_value(result: Any, tool_name: str) -> Any:
    """Map an MCP ``CallToolResult`` to wairu's dict-result convention.

    Args:
        result: An object with ``content`` / ``isError`` /
            ``structuredContent`` attributes (the SDK's ``CallToolResult``).
        tool_name: Remote tool name, for error messages.

    Returns:
        ``{"error": ...}`` when the server flagged an error; otherwise the
        ``structuredContent`` dict when present, else ``{"text": ...}`` built
        from the text content items (non-text items are noted, not decoded).
    """
    texts: list[str] = []
    unsupported: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            texts.append(text)
        else:
            unsupported.append(type(item).__name__)
    text = "\n".join(texts)

    if getattr(result, "isError", False):
        return {"error": text or f"MCP tool {tool_name!r} reported an error"}

    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured

    value: dict[str, Any] = {"text": text}
    if unsupported:
        value["unsupported_content"] = unsupported
    return value


def resource_to_dict(resource: Any) -> dict[str, Any]:
    """Map an MCP ``Resource`` to a plain dict for listing/display.

    Args:
        resource: An object with ``uri`` / ``name`` / ``description`` /
            ``mimeType`` attributes (the SDK's ``mcp.types.Resource``).

    Returns:
        A dict with stringified ``uri`` and the available metadata.
    """
    return {
        "uri": str(getattr(resource, "uri", "") or ""),
        "name": getattr(resource, "name", None) or "",
        "description": getattr(resource, "description", None) or "",
        "mimeType": getattr(resource, "mimeType", None) or "",
    }


def prompt_to_dict(prompt: Any) -> dict[str, Any]:
    """Map an MCP ``Prompt`` to a plain dict for listing/display.

    Args:
        prompt: An object with ``name`` / ``description`` / ``arguments``
            attributes (the SDK's ``mcp.types.Prompt``).

    Returns:
        A dict with the prompt name, description, and its argument specs
        (``name`` / ``description`` / ``required``).
    """
    arguments = []
    for arg in getattr(prompt, "arguments", None) or []:
        arguments.append(
            {
                "name": getattr(arg, "name", "") or "",
                "description": getattr(arg, "description", None) or "",
                "required": bool(getattr(arg, "required", False)),
            }
        )
    return {
        "name": getattr(prompt, "name", None) or "",
        "description": getattr(prompt, "description", None) or "",
        "arguments": arguments,
    }


def read_result_to_value(result: Any, uri: str) -> dict[str, Any]:
    """Map an MCP ``ReadResourceResult`` to wairu's dict-result convention.

    Args:
        result: An object with a ``contents`` list whose items carry ``text``
            (or an undecoded ``blob``) — the SDK's ``ReadResourceResult``.
        uri: The requested resource URI, echoed into the result.

    Returns:
        ``{"uri": ..., "text": ...}`` built from the text contents; binary
        (blob) contents are noted under ``unsupported_content`` rather than
        decoded.
    """
    texts: list[str] = []
    unsupported: list[str] = []
    for item in getattr(result, "contents", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            texts.append(text)
        else:
            unsupported.append(type(item).__name__)
    value: dict[str, Any] = {"uri": uri, "text": "\n".join(texts)}
    if unsupported:
        value["unsupported_content"] = unsupported
    return value


# ---------------------------------------------------------------------------
# MCPToolSource
# ---------------------------------------------------------------------------


class MCPToolSource:
    """A :class:`~wairu.plugins.sources.ToolSource` backed by one MCP server.

    The stdio transport and MCP client session live on a dedicated
    background thread with a private event loop, opened lazily on first use
    and torn down by :meth:`close`.  A server that fails to start (or a
    missing ``mcp`` SDK) degrades the source to an empty tool set after a
    single warning — sessions keep working.

    Args:
        server: The server's parsed config.
        connect_timeout: Seconds to wait for spawn + initialize + list_tools
            on first use before declaring the server failed.
    """

    def __init__(
        self,
        server: MCPServerConfig,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ) -> None:
        self._server = server
        self.name = f"mcp:{server.name}"
        self._connect_timeout = connect_timeout
        self._definitions: list[ToolDefinition] = []
        # Qualified name of the synthetic resource-read tool (added only when
        # ``expose_resources`` is set and the server offers resources).
        self._resource_tool_name = (
            f"{server.name}{TOOL_NAME_SEPARATOR}{RESOURCE_TOOL_NAME}"
        )
        # Resources cached at connect (only when ``expose_resources`` is set).
        self._resources: list[dict[str, Any]] = []
        # Lifecycle: "new" → "connected" | "failed" → "closed".
        self._state = "new"
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._session_future: concurrent.futures.Future[Any] | None = None
        self._close_event: asyncio.Event | None = None
        self._ready = threading.Event()
        # Set by _session_task's finally — i.e. only after the stdio_client /
        # ClientSession scopes have fully unwound (subprocess terminated).
        self._task_done = threading.Event()
        self._connect_error: Exception | None = None

    @property
    def server(self) -> MCPServerConfig:
        """The wrapped server config."""
        return self._server

    @property
    def state(self) -> str:
        """Lifecycle state: ``new``, ``connected``, ``failed``, or ``closed``."""
        return self._state

    # -- ToolSource protocol -------------------------------------------------

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """List this server's tools, connecting lazily on first use.

        Returns:
            The mapped definitions, or ``[]`` when the server is
            unavailable (failed to start, SDK missing, or closed).
        """
        self._ensure_connected()
        return list(self._definitions)

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute ``<server>__<tool>`` via the MCP session's ``call_tool``.

        Args:
            tool_name: Qualified tool name from :meth:`get_tool_definitions`.
            arguments: Keyword arguments from the LLM's tool call.

        Returns:
            The mapped result value (see :func:`call_result_to_value`).

        Raises:
            LookupError: If the server is unavailable or does not offer the
                tool.
        """
        # _ensure_connected blocks (subprocess spawn / handshake); keep the
        # event loop responsive by running it on a thread.
        connected = await asyncio.to_thread(self._ensure_connected)
        if not connected:
            raise LookupError(
                f"MCP server {self._server.name!r} is unavailable "
                f"(cannot execute {tool_name!r})"
            )
        if not any(td.name == tool_name for td in self._definitions):
            raise LookupError(
                f"Tool {tool_name!r} not found on MCP server {self._server.name!r}"
            )

        loop = self._loop
        if loop is None or self._session is None:
            raise LookupError(f"MCP server {self._server.name!r} connection was lost")

        # The synthetic resource-read tool routes to read_resource, not call_tool.
        if tool_name == self._resource_tool_name:
            uri = str((arguments or {}).get("uri", ""))
            future = asyncio.run_coroutine_threadsafe(self._read_resource_coro(uri), loop)
            return await asyncio.wrap_future(future)

        prefix = f"{self._server.name}{TOOL_NAME_SEPARATOR}"
        remote_name = tool_name[len(prefix):] if tool_name.startswith(prefix) else tool_name
        future = asyncio.run_coroutine_threadsafe(
            self._call_tool(remote_name, dict(arguments or {})), loop
        )
        return await asyncio.wrap_future(future)

    async def close(self) -> None:
        """Disconnect cleanly and stop the background worker (idempotent)."""
        await asyncio.to_thread(self._close_sync)

    # -- Connection lifecycle (worker thread + private loop) ------------------

    def _ensure_connected(self) -> bool:
        """Connect on first use; degrade (one warning) on failure.

        Returns:
            True when the session is usable.
        """
        with self._lock:
            if self._state == "connected":
                return True
            if self._state in ("failed", "closed"):
                return False

            sdk = _load_sdk(self._server.transport)
            if sdk is None:
                self._state = "failed"
                return False

            try:
                self._start_worker()
                assert self._loop is not None
                self._session_future = asyncio.run_coroutine_threadsafe(
                    self._session_task(sdk), self._loop
                )
                if not self._ready.wait(timeout=self._connect_timeout):
                    raise TimeoutError(
                        f"connect timed out after {self._connect_timeout:.0f}s"
                    )
                if self._connect_error is not None:
                    raise self._connect_error
            except Exception as e:
                self._state = "failed"
                logger.warning(
                    "MCP server %r failed to start (%s: %s) — its tools are skipped",
                    self._server.name,
                    type(e).__name__,
                    e,
                )
                self._stop_worker()
                return False

            self._state = "connected"
            logger.info(
                "MCP server %r connected: %d tool(s) available",
                self._server.name,
                len(self._definitions),
            )
            return True

    def _start_worker(self) -> None:
        """Start the dedicated event-loop thread for this server's MCP I/O."""
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=loop.run_forever,
            name=f"wairu-mcp-{self._server.name}",
            daemon=True,
        )
        thread.start()
        self._loop = loop
        self._thread = thread

    def _build_transport(self, sdk: SimpleNamespace) -> Any:
        """Build the (not-yet-entered) transport context manager for config.

        Only the transport differs between ``stdio`` / ``sse`` / ``http``;
        the caller enters it and drives a :class:`ClientSession` identically.
        """
        transport = self._server.transport
        if transport == "sse":
            return sdk.sse_client(
                url=self._server.url,
                headers=self._server.headers or None,
            )
        if transport == "http":
            return sdk.streamablehttp_client(
                url=self._server.url,
                headers=self._server.headers or None,
            )
        # stdio (default)
        env: dict[str, str] | None = None
        if self._server.env:
            env = dict(sdk.get_default_environment())
            env.update(self._server.env)
        params = sdk.StdioServerParameters(
            command=self._server.command,
            args=list(self._server.args),
            env=env,
        )
        return sdk.stdio_client(params)

    async def _session_task(self, sdk: SimpleNamespace) -> None:
        """Own the transport + session for their whole lifetime (one task).

        The anyio scopes inside the transport client must be entered and
        exited by the same task, so this task connects, lists tools, signals
        readiness, then parks on a close event until :meth:`close`.
        """
        self._close_event = asyncio.Event()
        try:
            async with self._build_transport(sdk) as streams:
                # stdio/sse yield (read, write); streamable-http yields a
                # third get-session-id callback we don't need.
                read_stream, write_stream = streams[0], streams[1]
                async with sdk.ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listing = await session.list_tools()
                    definitions = [
                        mcp_tool_to_definition(
                            self._server,
                            t,
                            self._make_handler(
                                f"{self._server.name}{TOOL_NAME_SEPARATOR}{t.name}"
                            ),
                        )
                        for t in (getattr(listing, "tools", None) or [])
                    ]
                    self._session = session
                    if self._server.expose_resources:
                        self._resources = await self._list_resources_coro()
                        resource_tool = self._build_resource_tool(definitions)
                        if resource_tool is not None:
                            definitions.append(resource_tool)
                    self._definitions = definitions
                    self._ready.set()
                    await self._close_event.wait()
        except Exception as e:
            if not self._ready.is_set():
                self._connect_error = e
            else:
                # Post-connect teardown noise (server died / transport close).
                logger.debug("MCP server %r session ended: %s", self._server.name, e)
        finally:
            self._session = None
            self._ready.set()
            self._task_done.set()

    def _make_handler(self, qualified_name: str) -> Callable[..., Any]:
        """Bind a fallback async handler routing through :meth:`execute`."""

        async def _handler(**kwargs: Any) -> Any:
            return await self.execute(qualified_name, kwargs)

        return _handler

    async def _call_tool(self, remote_name: str, arguments: dict[str, Any]) -> Any:
        """Run one ``call_tool`` on the worker loop and map its result."""
        session = self._session
        if session is None:
            raise RuntimeError(f"MCP server {self._server.name!r} session is closed")
        result = await session.call_tool(remote_name, arguments)
        return call_result_to_value(result, remote_name)

    # -- Resources / prompts (optional consumption) --------------------------

    def _build_resource_tool(self, existing: list[ToolDefinition]) -> ToolDefinition | None:
        """Build the synthetic ``<server>__read_resource`` tool, or ``None``.

        Returns ``None`` when the server offered no resources, or when a real
        tool already occupies the synthetic tool's qualified name (the real
        tool wins).
        """
        if not self._resources:
            return None
        if any(td.name == self._resource_tool_name for td in existing):
            logger.debug(
                "MCP server %r has a real tool named %r — skipping synthetic "
                "resource tool",
                self._server.name,
                RESOURCE_TOOL_NAME,
            )
            return None
        return ToolDefinition(
            name=self._resource_tool_name,
            description=(
                f"Read a resource exposed by MCP server {self._server.name!r} "
                f"by its URI ({len(self._resources)} resource(s) available; "
                "list them with `wairu mcp resources`)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "uri": {
                        "type": "string",
                        "description": "URI of the resource to read.",
                    }
                },
                "required": ["uri"],
            },
            handler=self._make_handler(self._resource_tool_name),
            requires_approval=False,
            risk_level="low",
            idempotent=True,
            execution_target="mcp",
            tags=["mcp", self._server.name, "resource"],
        )

    async def _list_resources_coro(self) -> list[dict[str, Any]]:
        """List the server's resources on the worker loop (guarded)."""
        session = self._session
        lister = getattr(session, "list_resources", None)
        if session is None or lister is None:
            return []
        try:
            listing = await lister()
        except Exception as e:
            logger.debug(
                "MCP server %r list_resources unsupported/failed: %s",
                self._server.name,
                e,
            )
            return []
        return [resource_to_dict(r) for r in (getattr(listing, "resources", None) or [])]

    async def _list_prompts_coro(self) -> list[dict[str, Any]]:
        """List the server's prompts on the worker loop (guarded)."""
        session = self._session
        lister = getattr(session, "list_prompts", None)
        if session is None or lister is None:
            return []
        try:
            listing = await lister()
        except Exception as e:
            logger.debug(
                "MCP server %r list_prompts unsupported/failed: %s",
                self._server.name,
                e,
            )
            return []
        return [prompt_to_dict(p) for p in (getattr(listing, "prompts", None) or [])]

    async def _read_resource_coro(self, uri: str) -> Any:
        """Read one resource on the worker loop and map its result."""
        session = self._session
        reader = getattr(session, "read_resource", None)
        if session is None or reader is None:
            return {"error": f"MCP server {self._server.name!r} does not support resources"}
        result = await reader(uri)
        return read_result_to_value(result, uri)

    async def _run_on_worker(self, coro_factory: Callable[[], Any]) -> Any:
        """Ensure connected, then run a worker-loop coroutine to completion.

        Returns ``None`` when the server is unavailable.
        """
        connected = await asyncio.to_thread(self._ensure_connected)
        loop = self._loop
        if not connected or loop is None or self._session is None:
            return None
        future = asyncio.run_coroutine_threadsafe(coro_factory(), loop)
        return await asyncio.wrap_future(future)

    async def list_resources(self) -> list[dict[str, Any]]:
        """List the server's MCP resources (connecting lazily).

        Returns:
            A list of ``{"uri", "name", "description", "mimeType"}`` dicts, or
            ``[]`` when the server is unavailable or offers no resources.
        """
        result = await self._run_on_worker(self._list_resources_coro)
        return result or []

    async def list_prompts(self) -> list[dict[str, Any]]:
        """List the server's MCP prompts (connecting lazily).

        Returns:
            A list of ``{"name", "description", "arguments"}`` dicts, or ``[]``
            when the server is unavailable or offers no prompts.
        """
        result = await self._run_on_worker(self._list_prompts_coro)
        return result or []

    async def read_resource(self, uri: str) -> Any:
        """Read a resource by URI (connecting lazily).

        Args:
            uri: The resource URI (from :meth:`list_resources`).

        Returns:
            ``{"uri", "text"}`` (see :func:`read_result_to_value`).

        Raises:
            LookupError: If the server is unavailable.
        """
        result = await self._run_on_worker(lambda: self._read_resource_coro(uri))
        if result is None:
            raise LookupError(
                f"MCP server {self._server.name!r} is unavailable (cannot read {uri!r})"
            )
        return result

    def _close_sync(self) -> None:
        """Synchronous core of :meth:`close` (safe from any thread)."""
        with self._lock:
            if self._state == "closed":
                return
            was_connected = self._state == "connected"
            self._state = "closed"
            self._stop_worker()
            self._definitions = []
            self._resources = []
        if was_connected:
            logger.info("MCP server %r disconnected", self._server.name)

    def _stop_worker(self) -> None:
        """Unwind the session task, stop the loop, and join the thread.

        A task parked on the close event exits gracefully through its
        context managers.  A task still stuck mid-connect (hung spawn or
        handshake — it parks only after signalling ready) is **cancelled**
        instead, so the anyio scopes unwind and ``stdio_client``'s exit
        terminates the server subprocess: stopping the loop while those
        scopes are open would leak the child past :meth:`close` and past
        wairu's own lifetime.
        """
        loop = self._loop
        thread = self._thread
        session_future = self._session_future
        close_event = self._close_event
        self._loop = None
        self._thread = None
        self._session = None
        self._session_future = None
        self._close_event = None

        if loop is None:
            return
        try:
            exited = False
            if session_future is not None and self._ready.is_set():
                # The task reached (or already left) its park on the close
                # event — unparking lets it exit through the context managers.
                if close_event is not None:
                    loop.call_soon_threadsafe(close_event.set)
                try:
                    session_future.result(timeout=5.0)
                    exited = True
                except Exception as e:
                    logger.debug(
                        "MCP server %r session task exit: %s", self._server.name, e
                    )
                    # A raised task exception still means the scopes unwound.
                    exited = self._task_done.is_set()
            if session_future is not None and not exited:
                # Stuck mid-connect (hung handshake) or unresponsive: cancel
                # the task and wait for _task_done, which _session_task sets
                # only after stdio_client terminated the subprocess.
                session_future.cancel()
                if not self._task_done.wait(timeout=10.0):
                    logger.warning(
                        "MCP server %r session task did not unwind after cancel — "
                        "its subprocess may be left running",
                        self._server.name,
                    )
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5.0)
            if not loop.is_running():
                loop.close()
        except Exception as e:
            logger.debug("MCP server %r worker teardown: %s", self._server.name, e)

    def __repr__(self) -> str:
        return (
            f"<MCPToolSource server={self._server.name!r} "
            f"transport={self._server.transport!r} state={self._state!r} "
            f"tools={len(self._definitions)}>"
        )


__all__ = [
    "DEFAULT_CONNECT_TIMEOUT",
    "RESOURCE_TOOL_NAME",
    "TOOL_NAME_SEPARATOR",
    "TRANSPORTS",
    "MCPServerConfig",
    "MCPToolSource",
    "build_mcp_sources",
    "call_result_to_value",
    "load_mcp_config",
    "load_mcp_server_configs",
    "mcp_tool_to_definition",
    "prompt_to_dict",
    "read_result_to_value",
    "resource_to_dict",
]
