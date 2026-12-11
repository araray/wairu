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
the server. The first :meth:`MCPToolSource.get_tool_definitions` (or
:meth:`MCPToolSource.execute`) call connects. A lost connection withdraws
its catalog and subsequent discovery reconnects after a capped delay.
All MCP I/O runs on a dedicated background thread with its own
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
import inspect
import logging
import math
import sys
import threading
import time
from concurrent.futures import CancelledError as WorkerCancelled
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlsplit

from wairu.plugins.base import ToolDefinition
from wairu.plugins.mcp_resources import (
    MAX_RESOURCE_TEXT,
    RESOURCE_LIST_TOOL,
    RESOURCE_TEMPLATE_TOOL,
    RESOURCE_TOOL_NAME,
    ResourceInventory,
    expand_resource_template,
    read_result_to_value,
    resource_to_dict,
    validate_resource_uri,
)
from wairu.sessions.journal import contract_digest

if TYPE_CHECKING:
    import concurrent.futures

logger = logging.getLogger(__name__)

_progress_observer: ContextVar[Callable | None] = ContextVar("mcp_progress_observer", default=None)


@contextmanager
def observe_mcp_progress(callback):
    token = _progress_observer.set(callback)
    try:
        yield
    finally:
        _progress_observer.reset(token)


class _MCPProgress:
    """Relay bounded numeric updates to the caller's event loop."""

    def __init__(self, observer):
        self.observer = observer
        self.loop = asyncio.get_running_loop()
        self.pending = None
        self.closed = False
        self.last = -1.0
        self.next_update = 0.0

    async def update(self, progress: float, total: float | None, _message: str | None = None):
        if (not math.isfinite(progress) or progress < 0 or progress <= self.last
                or (total is not None and (not math.isfinite(total) or total <= 0 or progress > total))):
            return
        now = time.monotonic()
        if self.closed or now < self.next_update or (self.pending is not None and not self.pending.done()):
            return
        self.last = progress
        self.next_update = now + 0.5
        update = self._deliver(progress, total)
        try:
            self.pending = asyncio.run_coroutine_threadsafe(update, self.loop)
        except RuntimeError:
            update.close()

    async def _deliver(self, progress, total):
        if not self.closed:
            await self.observer(progress, total)

    def close(self):
        self.closed = True
        if self.pending is not None:
            self.pending.cancel()


# Separator between the server name and the remote tool name.
TOOL_NAME_SEPARATOR = "__"

# Seconds to wait for a server to spawn + initialize + list tools.
DEFAULT_CONNECT_TIMEOUT = 15.0
MAX_TOOL_PAGES = 32
MAX_SERVER_TOOLS = 512
CATALOG_RETRY_DELAY = 1.0
RECONNECT_INITIAL_DELAY = 1.0
RECONNECT_MAX_DELAY = 30.0

# Supported client transports.
TRANSPORTS = ("stdio", "sse", "http")

# Emit the "mcp SDK missing" warning only once per process, no matter how
# many servers are configured.
_sdk_warning_emitted = False


class MCPCallUnconfirmed(RuntimeError):
    """No conclusive reply arrived for an MCP call that may have reached the server."""


class MCPToolUnavailable(LookupError):
    """The bound MCP tool failed a local availability check before dispatch."""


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
        expose_resources: Offer namespaced read-only resource inventory and
            resource read tools when the server supports them. Default false.
        deferred: In the coding loop, advertise tool schemas after a
            matching find_tools call. Default false.
        call_timeout_seconds: Optional positive deadline for a tool call.
            A timeout leaves the remote outcome unknown.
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
    deferred: bool = False
    call_timeout_seconds: float | None = None

    def __post_init__(self):
        if not _valid_call_timeout(self.call_timeout_seconds):
            raise ValueError("MCP call_timeout_seconds must be a positive, finite number")

    def binding_record(self) -> dict:
        """Preserve the original MCP contract when no call deadline was selected."""
        record = asdict(self)
        if self.call_timeout_seconds is None:
            del record["call_timeout_seconds"]
        return record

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
        call_timeout = section.get("call_timeout_seconds")
        if not _valid_call_timeout(call_timeout):
            logger.warning("MCP server %r skipped: call_timeout_seconds must be positive and finite", name)
            return None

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
            deferred=section.get("deferred") is True,
            call_timeout_seconds=call_timeout,
        )


def load_mcp_server_configs(mcp_section: Any, *, strict: bool = False) -> list[MCPServerConfig]:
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
        if strict:
            _validate_mcp_server_config(str(name), section)
        parsed = MCPServerConfig.from_config(str(name), section)
        if parsed is not None:
            configs.append(parsed)
    return configs


def _validate_mcp_server_config(name: str, section: Any) -> None:
    """Validate an entire reload candidate without logging submitted values."""
    shapes = {
        "command": str, "args": list, "env": dict, "enabled": bool, "allow": list,
        "transport": str, "url": str, "headers": dict, "expose_resources": bool, "deferred": bool,
    }
    invalid = f"Invalid MCP server settings for {name!r}"
    if not isinstance(section, dict) or any(type(section[key]) is not kind for key, kind in shapes.items() if key in section):
        raise ValueError(invalid)
    if not _valid_call_timeout(section.get("call_timeout_seconds")):
        raise ValueError(invalid + ". call_timeout_seconds must be positive and finite.")
    transport = section.get("transport", "").strip().lower() or "stdio"
    if transport == "stdio":
        if not section.get("command", "").strip():
            raise ValueError(invalid)
        return
    if transport not in TRANSPORTS:
        raise ValueError(invalid)
    try:
        endpoint = urlsplit(section.get("url", "").strip())
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError(invalid) from None


def _valid_call_timeout(value):
    return value is None or (type(value) in (int, float) and 0 < value <= sys.float_info.max)


def load_mcp_config(config_path: Path | None = None) -> dict[str, Any]:
    """Resolve the client MCP table using the same file policy across hosts."""
    from wairu.config.resolver import resolve_config

    return resolve_config(config_path, scope="mcp").values["wairu"]["mcp"]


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
        deepcopy(schema) if isinstance(schema, dict) else {"type": "object", "properties": {}}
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


def prompt_preview(result: Any) -> dict:
    """Keep prompt messages separate and omit unsupported content from the preview."""
    messages = []
    unsupported = set()
    remaining = MAX_RESOURCE_TEXT
    truncated = False
    for message in getattr(result, "messages", ()):
        content = message.content
        if getattr(content, "type", None) != "text":
            unsupported.add(content.type)
            continue
        if remaining < 32:
            truncated = True
            break
        remaining -= 32  # Keep even empty messages within the output budget.
        raw = content.text[:remaining + 1].encode("utf-8", "replace")
        messages.append({"role": message.role, "text": raw[:remaining].decode("utf-8", "ignore")})
        if len(raw) > remaining:
            truncated = True
            break
        remaining -= len(raw)
    return {"messages": messages, "unsupported_content": sorted(unsupported), "truncated": truncated}


# ---------------------------------------------------------------------------
# MCPToolSource
# ---------------------------------------------------------------------------


async def _complete_listing(lister, field_name):
    items = []
    seen = set()
    cursor = None
    for _ in range(MAX_TOOL_PAGES):
        result = await lister(cursor=cursor) if cursor else await lister()
        items.extend(getattr(result, field_name))
        if len(items) > MAX_SERVER_TOOLS:
            raise ValueError("MCP inventory exceeds the item limit")
        cursor = getattr(result, "nextCursor", None)
        if not cursor:
            return items
        if cursor in seen:
            raise ValueError("MCP inventory cursor repeated")
        seen.add(cursor)
    raise ValueError("MCP inventory exceeds the page limit")


@dataclass(frozen=True)
class _CatalogTool:
    definition: ToolDefinition
    contract: str
    remote_name: str | None  # None denotes the synthetic resource reader.


class _ObservedReadStream:
    """Watch the SDK's receive stream finish, including while the client is idle."""

    def __init__(self, stream, ended):
        self._stream = stream
        self._ended = ended

    async def __aenter__(self):
        self._iterator = await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc):
        try:
            return await self._stream.__aexit__(*exc)
        finally:
            self._ended()

    async def __aiter__(self):
        try:
            async for message in self._iterator:
                yield message
        finally:
            self._ended()


def _connect_failure(exc):
    if isinstance(exc, BaseExceptionGroup):
        reasons = {_connect_failure(error) for error in exc.exceptions}
        for reason in ("authentication_required", "startup_timeout", "executable_unavailable"):
            if reason in reasons:
                return reason
    if getattr(getattr(exc, "response", None), "status_code", None) in (401, 403):
        return "authentication_required"
    if isinstance(exc, TimeoutError):
        return "startup_timeout"
    if isinstance(exc, (FileNotFoundError, PermissionError)):
        return "executable_unavailable"
    return "start_failed"


class MCPToolSource:
    """A :class:`~wairu.plugins.sources.ToolSource` backed by one MCP server.

    The stdio transport and MCP client session live on a dedicated
    background thread with a private event loop, opened lazily on first use
    and torn down by :meth:`close`. A failed startup produces an empty tool
    set for that source. The next eligible lookup can retry after backoff.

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
        self.deferred = server.deferred
        self._connect_timeout = connect_timeout
        self._catalog: dict[str, _CatalogTool] = {}
        self._catalog_version = 0
        self._listed_version = -1
        self._list_retry_at = 0.0
        self._listing_lock: asyncio.Lock | None = None
        self._capabilities: Any = None
        self._inventories: dict[str, ResourceInventory] = {}
        self._resource_revision = 0
        self._resource_lock: asyncio.Lock | None = None
        self._state = "new"
        self._epoch = 0
        self._retry_at = 0.0
        self._backoff = RECONNECT_INITIAL_DELAY
        self._failure = None
        self._transport_lost = False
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
        self._server_binding = contract_digest({
            "name": server.name, "transport": server.transport, "command": server.command,
            "args": list(server.args), "url": server.url,
            **({"call_timeout_seconds": server.call_timeout_seconds} if server.call_timeout_seconds is not None else {}),
        })

    @property
    def server(self) -> MCPServerConfig:
        """The wrapped server config."""
        return self._server

    @property
    def state(self) -> str:
        """Current availability, including an idle transport loss."""
        if self._state == "connected" and self._transport_lost:
            return "disconnected"
        return self._state

    @property
    def catalog_ready(self) -> bool:
        return self.state == "connected" and self._listed_version == self._catalog_version

    def health(self) -> dict[str, Any]:
        state = self.state
        reason = "transport_lost" if state == "disconnected" else self._failure
        if state == "connected" and self._list_retry_at:
            reason = "catalog_unavailable"
        retry_at = self._list_retry_at if reason == "catalog_unavailable" else self._retry_at
        return {
            "server": self._server.name, "transport": self._server.transport, "state": state,
            "reason": reason, "retry_in_seconds": max(0.0, retry_at - time.monotonic()),
            "tools": len(self._catalog) if self.catalog_ready else 0,
        }

    # -- ToolSource protocol -------------------------------------------------

    def cached_tool_definitions(self) -> list[ToolDefinition] | None:
        """Read a complete current catalog without connecting or refreshing it."""
        epoch, version, catalog = self._epoch, self._listed_version, self._catalog
        if not self.catalog_ready or version != self._catalog_version:
            return None
        definitions = [deepcopy(tool.definition) for tool in catalog.values()]
        if not self.catalog_ready or epoch != self._epoch or version != self._catalog_version:
            return None
        return definitions

    def has_current_tool_contract(self, name: str, contract: str) -> bool:
        """Check an already discovered tool without issuing a new MCP request."""
        epoch, version, catalog = self._epoch, self._listed_version, self._catalog
        tool = catalog.get(name)
        return bool(tool and tool.contract == contract and self.catalog_ready
                    and epoch == self._epoch and version == self._catalog_version and catalog is self._catalog)

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """List this server's tools, connecting lazily on first use.

        Returns:
            The mapped definitions, or ``[]`` when the server is
            unavailable (failed to start, SDK missing, or closed).
        """
        if not self._ensure_connected():
            return []
        epoch = self._epoch
        if self._listed_version != self._catalog_version:
            future = self._submit(self._refresh_catalog, epoch=epoch)
            if future is None:
                return []
            try:
                catalog = future.result(timeout=self._connect_timeout)
            except (TimeoutError, WorkerCancelled):
                # A slow catalog must only affect this source. A later list
                # or call can adopt the result of the pending refresh.
                return []
        else:
            catalog = self._catalog
        if self.state != "connected" or self._epoch != epoch:
            return []
        # Catalog policy stamping mutates ToolDefinitions in place.
        return [deepcopy(tool.definition) for tool in catalog.values()]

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
        return await self._execute(tool_name, arguments)

    async def _execute(self, tool_name, arguments, *, contract=None, epoch=None):
        observer = _progress_observer.get()
        progress = _MCPProgress(observer) if observer is not None else None
        try:
            value = await self._run_on_worker(
                lambda: self._invoke_current(tool_name, dict(arguments or {}), contract, progress), epoch=epoch,
            )
        finally:
            if progress is not None:
                progress.close()
        if value is None:
            raise MCPToolUnavailable(
                f"MCP server {self._server.name!r} is unavailable or reconnected. "
                f"Start a new turn to call {tool_name!r}."
            )
        return value

    async def close(self) -> None:
        """Disconnect cleanly and stop the background worker (idempotent)."""
        await asyncio.to_thread(self._close_sync)

    # -- Connection lifecycle (worker thread + private loop) ------------------

    def _ensure_connected(self) -> bool:
        """Connect on demand, respecting the retry window for this server."""
        with self._lock:
            if self.state == "connected":
                return True
            if self._state == "closed" or self._failure == "sdk_unavailable" or time.monotonic() < self._retry_at:
                return False
            if not self._stop_worker():
                self._retry_at = time.monotonic() + RECONNECT_MAX_DELAY
                return False

            sdk = _load_sdk(self._server.transport)
            if sdk is None:
                self._state = "failed"
                self._failure = "sdk_unavailable"
                return False

            self._state = "connecting"
            self._epoch += 1
            self._ready.clear()
            self._task_done.clear()
            self._connect_error = None
            self._transport_lost = False
            self._retry_at = 0.0
            self._list_retry_at = 0.0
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
                if self._session is None or self._transport_lost:
                    raise ConnectionError("Connection ended during discovery")
            except Exception as e:
                self._state = "failed"
                self._failure = _connect_failure(e)
                self._stop_worker()
                self._retry_at = time.monotonic() + self._backoff
                self._backoff = min(self._backoff * 2, RECONNECT_MAX_DELAY)
                logger.warning("MCP server %r failed to start (%s)", self._server.name, self._failure)
                return False

            self._state = "connected"
            self._failure = None
            self._backoff = RECONNECT_INITIAL_DELAY
            logger.info(
                "MCP server %r connected: %d tool(s) available",
                self._server.name,
                len(self._catalog),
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
        self._listing_lock = asyncio.Lock()
        self._resource_lock = asyncio.Lock()
        self._inventories.clear()
        try:
            async with self._build_transport(sdk) as streams:
                # stdio/sse yield (read, write); streamable-http yields a
                # third get-session-id callback we don't need.
                read_stream = _ObservedReadStream(streams[0], self._mark_disconnected)
                write_stream = streams[1]
                async with sdk.ClientSession(read_stream, write_stream, message_handler=self._catalog_notification) as session:
                    initialization = await session.initialize()
                    self._capabilities = getattr(initialization, "capabilities", None)
                    self._session = session
                    await self._refresh_catalog(initial=True)
                    self._ready.set()
                    await self._close_event.wait()
        except Exception as e:
            if not self._ready.is_set():
                self._connect_error = e
            else:
                # Post-connect teardown noise (server died / transport close).
                logger.debug("MCP server %r session ended (%s)", self._server.name, type(e).__name__)
        finally:
            self._mark_disconnected()
            self._session = None
            self._catalog = {}
            self._inventories.clear()
            self._catalog_version += 1
            self._ready.set()
            self._task_done.set()

    def _mark_disconnected(self):
        if self._transport_lost or self._state == "closed" or (self._close_event and self._close_event.is_set()):
            return
        self._retry_at = time.monotonic() + RECONNECT_INITIAL_DELAY
        self._transport_lost = True

    def _http_session_expired(self, exc: Exception) -> bool:
        # The Streamable HTTP SDK maps a rejected session ID (HTTP 404)
        # to this MCP error while its local receive stream stays open.
        error = getattr(exc, "error", None)
        return (self._server.transport == "http"
                and getattr(error, "code", None) == 32600 and getattr(error, "message", None) == "Session terminated")

    async def _catalog_notification(self, notification):
        # The SDK receives replies and notifications on the same loop. Mark
        # the catalog dirty here and let the next listing or call refresh it.
        method = getattr(getattr(notification, "root", None), "method", None)
        if method == "notifications/tools/list_changed":
            self._catalog_version += 1
        elif method == "notifications/resources/list_changed":
            self._resource_revision += 1
            self._inventories.clear()
            if self._server.expose_resources and self._capabilities is None:
                self._catalog_version += 1

    async def _refresh_catalog(self, *, initial=False):
        if self._transport_lost or self._session is None or self._listing_lock is None:
            return {}
        async with self._listing_lock:
            if self._listed_version == self._catalog_version:
                return self._catalog
            if time.monotonic() < self._list_retry_at:
                return {}
            try:
                async with asyncio.timeout(self._connect_timeout):
                    for _ in range(2):
                        version = self._catalog_version
                        catalog = await self._list_catalog()
                        if self._transport_lost:
                            raise ConnectionError("Connection ended during discovery")
                        if version == self._catalog_version:
                            self._catalog = catalog
                            self._listed_version = version
                            self._list_retry_at = 0.0
                            return catalog
                    raise ValueError("Catalog changed during discovery")
            except Exception as exc:
                if self._http_session_expired(exc):
                    self._mark_disconnected()
                if initial:
                    raise
                self._list_retry_at = time.monotonic() + CATALOG_RETRY_DELAY
                logger.warning("MCP server %r catalog refresh failed — its tools are temporarily unavailable",
                               self._server.name)
                return {}

    async def _list_catalog(self):
        session = self._session
        catalog = {}
        prefix = f"{self._server.name}{TOOL_NAME_SEPARATOR}"
        if self._capabilities is None or self._capabilities.tools is not None:
            for tool in await _complete_listing(session.list_tools, "tools"):
                name = prefix + tool.name
                if name in catalog:
                    raise ValueError("MCP tool catalog contains a duplicate name")
                describe = getattr(tool, "model_dump", None)
                descriptor = describe(mode="json") if callable(describe) else vars(tool)
                contract = contract_digest({"server": self._server_binding, "tool": descriptor})
                definition = mcp_tool_to_definition(self._server, tool, self._make_handler(name, contract))
                catalog[name] = _CatalogTool(definition, contract, tool.name)
        if self._server.expose_resources and await self._advertises_resources():
            for operation in (RESOURCE_LIST_TOOL, RESOURCE_TEMPLATE_TOOL, RESOURCE_TOOL_NAME):
                name = prefix + operation
                if name not in catalog:
                    contract = contract_digest({"server": self._server_binding, "resource_tool": operation, "version": 1})
                    definition = self._build_resource_tool(name, operation, contract)
                    catalog[name] = _CatalogTool(definition, contract, None)
        return catalog

    async def _advertises_resources(self):
        if self._capabilities is not None:
            return self._capabilities.resources is not None
        return bool((await self._inventory("resources")).rows or (await self._inventory("resourceTemplates")).rows)

    def _make_handler(self, qualified_name: str, contract: str) -> Callable[..., Any]:
        """Bind the advertised tool contract to its execution."""
        epoch = self._epoch

        async def _handler(**kwargs: Any) -> Any:
            return await self._execute(qualified_name, kwargs, contract=contract, epoch=epoch)

        _handler.mcp_contract = contract
        _handler.mcp_epoch = epoch
        return _handler

    async def _resolve_current(self, tool_name, contract):
        catalog = await self._refresh_catalog()
        tool = catalog.get(tool_name)
        if contract is not None and (tool is None or tool.contract != contract):
            raise MCPToolUnavailable(
                f"MCP tool {tool_name!r} changed or is unavailable. Start a new turn to refresh its definition."
            )
        if tool is None:
            raise MCPToolUnavailable(f"Tool {tool_name!r} not found on MCP server {self._server.name!r}")
        return tool

    async def require_current(self, definition: ToolDefinition) -> None:
        """Check the advertised contract before asking for approval."""
        contract = getattr(definition.handler, "mcp_contract", None)
        tool = await self._run_on_worker(lambda: self._resolve_current(definition.name, contract),
                                         epoch=getattr(definition.handler, "mcp_epoch", None))
        if tool is None:
            raise MCPToolUnavailable(f"MCP server {self._server.name!r} is unavailable or reconnected. Start a new turn.")

    async def _invoke_current(self, tool_name, arguments, contract, progress=None):
        tool = await self._resolve_current(tool_name, contract)
        if tool.remote_name is None:
            operation = tool_name.removeprefix(f"{self._server.name}{TOOL_NAME_SEPARATOR}")
            if operation == RESOURCE_TOOL_NAME:
                uri = await self._admit_resource_uri(arguments)
                return await self._read_resource_coro(uri)
            field_name = "resources" if operation == RESOURCE_LIST_TOOL else "resourceTemplates"
            cursor = arguments.get("cursor")
            if arguments.keys() - {"cursor"}:
                raise ValueError("Supply only an optional MCP resource cursor")
            return (await self._inventory(field_name, cursor)).page(field_name, cursor)
        return await self._call_tool(tool.remote_name, arguments, progress=progress)

    async def _call_tool(self, remote_name: str, arguments: dict[str, Any], *, progress=None) -> Any:
        """Run one ``call_tool`` on the worker loop and map its result."""
        session = self._session
        if session is None:
            raise RuntimeError(f"MCP server {self._server.name!r} session is closed")
        options = {}
        if progress is not None:
            with suppress(TypeError, ValueError):
                if "progress_callback" in inspect.signature(session.call_tool).parameters:
                    options["progress_callback"] = progress.update
        try:
            async with asyncio.timeout(self._server.call_timeout_seconds):
                result = await session.call_tool(remote_name, arguments, **options)
        except Exception as exc:
            from anyio import BrokenResourceError, ClosedResourceError
            from httpx import TransportError
            from pydantic import ValidationError

            disconnected = self._transport_lost or self._http_session_expired(exc) or isinstance(
                exc, (ConnectionError, EOFError, BrokenResourceError, ClosedResourceError),
            )
            sdk_timeout = getattr(getattr(exc, "error", None), "code", None) == 408
            if not (disconnected or sdk_timeout or isinstance(exc, (TimeoutError, TransportError, ValidationError))):
                raise
            if disconnected:
                self._mark_disconnected()
            raise MCPCallUnconfirmed(f"MCP server {self._server.name!r} did not confirm the call. Its outcome is unknown.") from None
        return call_result_to_value(result, remote_name)

    # -- Resources / prompts (optional consumption) --------------------------

    def _build_resource_tool(self, name: str, operation: str, contract: str) -> ToolDefinition:
        if operation == RESOURCE_TOOL_NAME:
            description = "Read a listed resource URI, or use a listed uri_template with its variables."
            parameters = {
                "type": "object", "additionalProperties": False,
                "properties": {"uri": {"type": "string"}, "uri_template": {"type": "string"}, "variables": {"type": "object"}},
                "oneOf": [{"required": ["uri"]}, {"required": ["uri_template", "variables"]}],
            }
        else:
            kind = "resources" if operation == RESOURCE_LIST_TOOL else "parameterized resource URI templates"
            description = f"List {kind} from this MCP server. Pass next_cursor to continue the same inventory."
            parameters = {"type": "object", "additionalProperties": False, "properties": {"cursor": {"type": "string"}}}
        return ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=self._make_handler(name, contract),
            requires_approval=False,
            risk_level="low",
            idempotent=True,
            execution_target="mcp",
            tags=["mcp", self._server.name, "resource"],
        )

    async def _inventory(self, field_name, cursor=None):
        lock = self._resource_lock
        if lock is None or self._session is None or self._transport_lost:
            raise LookupError("MCP resource inventory is unavailable")
        async with lock:
            cached = self._inventories.get(field_name)
            if cached is not None and time.monotonic() < cached.expires:
                return cached
            if cursor is not None:
                raise ValueError("MCP resource cursor is stale. List again to start a new inventory.")
            revision = self._resource_revision
            rows = await self._collect_resource_inventory(field_name)
            if self._transport_lost or self._resource_revision != revision:
                raise LookupError("MCP resource inventory changed during discovery. List again.")
            self._inventories[field_name] = inventory = ResourceInventory(tuple(rows))
            return inventory

    async def _collect_resource_inventory(self, field_name):
        if self._capabilities is not None and self._capabilities.resources is None:
            return []
        template = field_name == "resourceTemplates"
        lister = getattr(self._session, RESOURCE_TEMPLATE_TOOL if template else RESOURCE_LIST_TOOL, None)
        if lister is None:
            return []
        try:
            async with asyncio.timeout(self._connect_timeout):
                items = await _complete_listing(lister, field_name)
        except ValueError:
            raise
        except Exception as exc:
            if getattr(getattr(exc, "error", None), "code", None) == -32601:
                return []
            self._record_resource_failure(exc)
            raise LookupError("MCP resource inventory is unavailable") from None
        rows = [resource_to_dict(item, template=template) for item in items]
        key = "uriTemplate" if template else "uri"
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError("MCP resource inventory contains duplicate locators")
        return rows

    async def _admit_resource_uri(self, arguments):
        if arguments.keys() == {"uri"}:
            uri = validate_resource_uri(arguments["uri"])
            inventory = await self._inventory("resources")
            if any(uri == row["uri"] for row in inventory.rows):
                return uri
            raise ValueError("Use a listed MCP resource URI or an advertised URI template")
        if arguments.keys() == {"uri_template", "variables"}:
            template = arguments["uri_template"]
            inventory = await self._inventory("resourceTemplates")
            if any(template == row["uriTemplate"] for row in inventory.rows):
                return expand_resource_template(template, arguments["variables"])
            raise ValueError("Select a URI template advertised by this MCP server")
        raise ValueError("Supply a URI or a uri_template and variables")

    def _record_resource_failure(self, exc):
        if self._http_session_expired(exc):
            self._mark_disconnected()

    async def _list_prompts_coro(self) -> list[dict[str, Any]]:
        if self._capabilities is not None and self._capabilities.prompts is None:
            return []
        lister = getattr(self._session, "list_prompts", None)
        if lister is None:
            return []
        try:
            async with asyncio.timeout(self._connect_timeout):
                items = await _complete_listing(lister, "prompts")
        except ValueError:
            raise
        except Exception as exc:
            if getattr(getattr(exc, "error", None), "code", None) == -32601:
                return []
            self._record_resource_failure(exc)
            raise LookupError("MCP prompt inventory is unavailable") from None
        rows = [prompt_to_dict(item) for item in items]
        if len({row["name"] for row in rows}) != len(rows):
            raise ValueError("MCP prompt inventory contains duplicate names")
        return rows

    async def _get_prompt_coro(self, name, arguments):
        rows = await self._list_prompts_coro()
        prompt = next((row for row in rows if row["name"] == name), None)
        if prompt is None:
            raise ValueError("Choose a prompt advertised by this MCP server")
        fields = {arg["name"]: arg["required"] for arg in prompt["arguments"]}
        if arguments.keys() - fields.keys():
            raise ValueError("Supply only arguments declared by the MCP prompt")
        if missing := [key for key, required in fields.items() if required and key not in arguments]:
            raise ValueError("Required prompt arguments · " + ", ".join(missing))
        try:
            async with asyncio.timeout(self._server.call_timeout_seconds or self._connect_timeout):
                result = await self._session.get_prompt(name, arguments=arguments)
        except Exception as exc:
            self._record_resource_failure(exc)
            raise LookupError("Could not render the selected MCP prompt") from None
        return prompt_preview(result)

    async def _read_resource_coro(self, uri: str, *, timeout=None) -> Any:
        """Read one resource on the worker loop and map its result."""
        session = self._session
        reader = getattr(session, "read_resource", None)
        if session is None or reader is None:
            return {"error": f"MCP server {self._server.name!r} does not support resources"}
        try:
            async with asyncio.timeout(timeout):
                result = await reader(uri)
        except Exception as exc:
            self._record_resource_failure(exc)
            raise LookupError("Could not read the selected MCP resource") from None
        return read_result_to_value(result, uri)

    def _submit(self, coro_factory, *, epoch):
        # During a reconnect the owner thread can hold this lock through
        # the handshake. Never block the caller's event loop on that lock.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if (self.state != "connected" or self._loop is None or self._session is None
                or (epoch is not None and self._epoch != epoch)):
                return None
            return asyncio.run_coroutine_threadsafe(coro_factory(), self._loop)
        finally:
            self._lock.release()

    async def _run_on_worker(self, coro_factory: Callable[[], Any], *, epoch=None) -> Any:
        """An admitted call stays on its connection. New work may reconnect."""
        if epoch is None and not await asyncio.to_thread(self._ensure_connected):
            return None
        future = self._submit(coro_factory, epoch=epoch)
        return await asyncio.wrap_future(future) if future is not None else None

    async def list_resources(self) -> list[dict[str, Any]]:
        """List the server's MCP resources (connecting lazily).

        Returns:
            A list of ``{"uri", "name", "description", "mimeType"}`` dicts, or
            ``[]`` when the server is unavailable or offers no resources.
        """
        return await self._list_resource_rows("resources")

    async def list_resource_templates(self) -> list[dict[str, Any]]:
        """List every bounded page of this server's URI templates."""
        return await self._list_resource_rows("resourceTemplates")

    async def _list_resource_rows(self, field_name):
        inventory = await self._run_on_worker(lambda: self._inventory(field_name))
        return deepcopy(list(inventory.rows)) if inventory is not None else []

    async def list_prompts(self) -> list[dict[str, Any]]:
        """List the server's MCP prompts (connecting lazily).

        Returns:
            A list of ``{"name", "description", "arguments"}`` dicts, or ``[]``
            when the server is unavailable or offers no prompts.
        """
        result = await self._run_on_worker(self._list_prompts_coro)
        return result or []

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> dict:
        """Render an advertised prompt as a bounded, operator-only preview."""
        result = await self._run_on_worker(lambda: self._get_prompt_coro(name, arguments))
        if result is None:
            raise LookupError("MCP server is unavailable")
        return result

    async def read_resource(self, uri: str) -> Any:
        """Read a resource by URI (connecting lazily).

        Args:
            uri: The resource URI (from :meth:`list_resources`).

        Returns:
            ``{"uri", "text"}`` (see :func:`read_result_to_value`).

        Raises:
            LookupError: If the server is unavailable.
        """
        uri = validate_resource_uri(uri)
        result = await self._run_on_worker(
            lambda: self._read_resource_coro(uri, timeout=self._server.call_timeout_seconds or self._connect_timeout),
        )
        if result is None:
            raise LookupError(f"MCP server {self._server.name!r} is unavailable")
        return result

    def _close_sync(self) -> None:
        """Synchronous core of :meth:`close` (safe from any thread)."""
        with self._lock:
            if self._state == "closed":
                return
            was_connected = self._state == "connected"
            self._state = "closed"
            self._stop_worker()
            self._catalog = {}
            self._inventories.clear()
        if was_connected:
            logger.info("MCP server %r disconnected", self._server.name)

    def _stop_worker(self) -> bool:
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
        if loop is None:
            return True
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
                        "MCP server %r session task exit (%s)", self._server.name, type(e).__name__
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
                    return False
            if loop.is_running():
                remaining = asyncio.run_coroutine_threadsafe(_stop_pending_calls(), loop)
                try:
                    remaining.result(timeout=2.0)
                except TimeoutError:
                    remaining.cancel()
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5.0)
            if thread is not None and thread.is_alive():
                return False
            loop.close()
        except Exception as e:
            logger.debug("MCP server %r worker teardown (%s)", self._server.name, type(e).__name__)
            return False
        self._loop = None
        self._thread = None
        self._session = None
        self._session_future = None
        self._close_event = None
        return True

    def __repr__(self) -> str:
        return (
            f"<MCPToolSource server={self._server.name!r} "
            f"transport={self._server.transport!r} state={self.state!r} "
            f"tools={len(self._catalog)}>"
        )


async def _stop_pending_calls():
    pending = asyncio.all_tasks() - {asyncio.current_task()}
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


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
