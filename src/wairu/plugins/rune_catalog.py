# src/wairu/plugins/rune_catalog.py
"""
RuneCatalog — the single tool-registration path (W3, plan §3.3).

Wairu plugin tools (and lazily-discovered MCP tools) register ONCE as
runtime Grimoire runes on the SHARED layered instance:

* plugin tools → ``wairu/plugins/<plugin>/<tool>``
* MCP tools    → ``wairu/mcp/<server>/<tool>``

``[wairu.grimoire.tool_policy]`` per-tool overrides are applied to the
:class:`~wairu.plugins.base.ToolDefinition` **before** rune creation, so
the rune carries the FINAL policy (``requires_approval`` / ``risk_level``
/ ``owasp``) — and both engines enforce the same one:

* the lite :class:`~wairu.sessions.tool_dispatch.ToolDispatcher` calls
  :meth:`RuneCatalog.apply_catalog_policy` (direct tools) and
  :meth:`RuneCatalog.sync` (tool sources) inside ``_aggregate_tools``;
* the Darwin bridge (:func:`wairu.sessions.darwin_stream.register_plugin_tools`)
  calls :meth:`RuneCatalog.apply_catalog_policy` before building handlers,
  and its tool metadata carries the ``rune_id``.

Execution stays host-side: the catalog maps ``rune_id → handler`` and
``tool_name → entry`` but handlers never leave wairu — a rune is a
contract, not an executable.

**MCP lazy discovery preserved** (risk register #6): nothing registers at
startup; :meth:`sync` registers-on-first-sight when the dispatcher first
aggregates a source's definitions (idempotent per tool name), and
definitions pass through with catalog policy applied.  The dispatcher's
first-wins name-collision rule is unchanged — the catalog records the
winner and never re-registers a shadowed name.

**Reload replay** (risk register #5): runtime-registered runes live only
in memory and are dropped when :meth:`GrimoireRuntime.reload` rebuilds the
layers; the catalog registers itself as a reload hook and replays its
source of record.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from wairu.plugins.base import ToolDefinition

logger = logging.getLogger(__name__)

__all__ = [
    "MCP_RUNE_PREFIX",
    "PLUGIN_RUNE_PREFIX",
    "CatalogEntry",
    "RuneCatalog",
    "ToolPolicyOverride",
    "parse_tool_policy",
]

#: Rune-id prefixes of the two runtime namespaces (plan §3.3).
PLUGIN_RUNE_PREFIX = "wairu/plugins"
MCP_RUNE_PREFIX = "wairu/mcp"

#: Valid ``risk_level`` values accepted from ``[wairu.grimoire.tool_policy]``.
_VALID_RISK_LEVELS = ("none", "low", "medium", "high")


@dataclass(frozen=True)
class ToolPolicyOverride:
    """One parsed ``[wairu.grimoire.tool_policy]`` entry (unset = keep)."""

    requires_approval: Optional[bool] = None
    risk_level: Optional[str] = None
    owasp: Optional[tuple[str, ...]] = None

    @property
    def empty(self) -> bool:
        return (
            self.requires_approval is None
            and self.risk_level is None
            and self.owasp is None
        )


def parse_tool_policy(section: Any) -> dict[str, ToolPolicyOverride]:
    """Parse ``[wairu.grimoire.tool_policy]`` into per-tool overrides.

    Keys are tool names; values are tables with any of
    ``requires_approval`` (bool), ``risk_level`` (one of none/low/medium/
    high), and ``owasp`` (list of category strings).  Malformed entries are
    skipped with a warning — a typo must not silently drop the whole
    policy table.
    """
    policies: dict[str, ToolPolicyOverride] = {}
    if not isinstance(section, Mapping):
        return policies
    for tool_name, raw in section.items():
        if not isinstance(raw, Mapping):
            logger.warning(
                "[wairu.grimoire.tool_policy] %s: expected a table, got %r — skipped",
                tool_name,
                type(raw).__name__,
            )
            continue
        requires_approval: Optional[bool] = None
        if "requires_approval" in raw:
            requires_approval = bool(raw["requires_approval"])
        risk_level: Optional[str] = None
        if "risk_level" in raw:
            candidate = str(raw["risk_level"]).strip().lower()
            if candidate in _VALID_RISK_LEVELS:
                risk_level = candidate
            else:
                logger.warning(
                    "[wairu.grimoire.tool_policy] %s: unknown risk_level %r "
                    "(valid: %s) — ignored",
                    tool_name,
                    raw["risk_level"],
                    ", ".join(_VALID_RISK_LEVELS),
                )
        owasp: Optional[tuple[str, ...]] = None
        if "owasp" in raw:
            value = raw["owasp"]
            if isinstance(value, (list, tuple)):
                owasp = tuple(str(item) for item in value)
            else:
                logger.warning(
                    "[wairu.grimoire.tool_policy] %s: owasp must be a list — ignored",
                    tool_name,
                )
        override = ToolPolicyOverride(
            requires_approval=requires_approval, risk_level=risk_level, owasp=owasp
        )
        if not override.empty:
            policies[str(tool_name)] = override
    return policies


@dataclass
class CatalogEntry:
    """The catalog's record for one tool name (the collision winner).

    Attributes:
        rune_id: The registered rune id, or ``None`` when rune registration
            is disabled (``register_plugin_tools = false``) — the entry
            still carries the final policy.
        definition: The policy-applied :class:`ToolDefinition` of record.
        source_label: Plugin name or tool-source label that registered it.
    """

    rune_id: Optional[str]
    definition: ToolDefinition
    source_label: str


class RuneCatalog:
    """Registers wairu tools as runes ONCE and owns their final policy.

    Args:
        runtime: The session's
            :class:`~wairu.integrations.grimoire_runtime.GrimoireRuntime`
            (the catalog registers runes on ``runtime.grimoire`` and hooks
            ``runtime.reload`` replay).
        tool_policy: The raw ``[wairu.grimoire.tool_policy]`` mapping.
        rune_id_prefix: Prefix for plugin runes (default ``wairu/plugins``).
        mcp_rune_id_prefix: Prefix for MCP-sourced runes (``wairu/mcp``).
        tool_tags: Extra tags stamped on generated runes.
        overwrite: Replace existing runtime runes with the same id.
        register_runes: When ``False`` (``register_plugin_tools = false``),
            the catalog still applies policy and records entries but skips
            grimoire rune registration (no ``rune_id`` stamped).
    """

    def __init__(
        self,
        runtime: Any,
        *,
        tool_policy: Any = None,
        rune_id_prefix: str = PLUGIN_RUNE_PREFIX,
        mcp_rune_id_prefix: str = MCP_RUNE_PREFIX,
        tool_tags: Optional[Iterable[str]] = None,
        overwrite: bool = True,
        register_runes: bool = True,
    ) -> None:
        self._runtime = runtime
        self._policies = parse_tool_policy(tool_policy)
        self._plugin_prefix = str(rune_id_prefix or PLUGIN_RUNE_PREFIX)
        self._mcp_prefix = str(mcp_rune_id_prefix or MCP_RUNE_PREFIX)
        self._tool_tags = [str(tag) for tag in (tool_tags or [])]
        self._overwrite = bool(overwrite)
        self._register_runes = bool(register_runes)
        # tool_name → entry (the collision winner; first-sight wins).
        self._entries: dict[str, CatalogEntry] = {}
        # rune_id → handler (execution stays host-side; never leaves wairu).
        self._handlers: dict[str, Any] = {}
        # Source of record for reload replay: (label, prefix, version, defs).
        self._registrations: list[tuple[str, str, str, list[ToolDefinition]]] = []
        # Serializes registration/sync vs. reload replay (risk register #5).
        self._lock = threading.RLock()
        add_hook = getattr(runtime, "add_reload_hook", None)
        if callable(add_hook):
            add_hook(self._on_runtime_reload)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def entries(self) -> dict[str, CatalogEntry]:
        """Snapshot of ``tool_name → CatalogEntry`` (copy)."""
        with self._lock:
            return dict(self._entries)

    def entry_for(self, tool_name: str) -> Optional[CatalogEntry]:
        """The catalog entry for *tool_name*, or ``None`` when unseen."""
        with self._lock:
            return self._entries.get(str(tool_name))

    def handler_for(self, rune_id: str) -> Optional[Any]:
        """The host-side handler bound to *rune_id*, or ``None``."""
        with self._lock:
            return self._handlers.get(str(rune_id))

    @property
    def registered_rune_count(self) -> int:
        """Number of runes registered on the shared instance."""
        with self._lock:
            return len(self._handlers)

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def _apply_policy_override(self, tool_def: ToolDefinition) -> None:
        """Apply the ``[wairu.grimoire.tool_policy]`` override in place."""
        override = self._policies.get(str(getattr(tool_def, "name", "")))
        if override is None:
            return
        if override.requires_approval is not None:
            tool_def.requires_approval = override.requires_approval
        if override.risk_level is not None:
            tool_def.risk_level = override.risk_level
        if override.owasp is not None:
            tool_def.owasp = list(override.owasp)

    def apply_catalog_policy(self, defs: Iterable[Any]) -> list[Any]:
        """Stamp ``rune_id`` + overwrite policy fields from the catalog.

        THE one policy seam (called from ``ToolDispatcher._aggregate_tools``
        and ``darwin_stream.register_plugin_tools``): definitions the
        catalog knows get the catalog's final policy (and rune id) copied
        onto them; unseen definitions pass through unchanged (MCP
        pass-through-until-synced).  Definitions are mutated in place —
        wairu tool definitions are session-owned dataclasses shared by both
        engines, which is exactly why one stamp fixes both.

        Returns:
            The same definitions, for chaining.
        """
        out = list(defs)
        with self._lock:
            for tool_def in out:
                entry = self._entries.get(str(getattr(tool_def, "name", "")))
                if entry is None:
                    continue
                record = entry.definition
                if hasattr(tool_def, "rune_id"):
                    tool_def.rune_id = entry.rune_id
                tool_def.requires_approval = record.requires_approval
                tool_def.risk_level = record.risk_level
                tool_def.owasp = list(record.owasp)
        return out

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_plugin(
        self,
        plugin_name: str,
        defs: Iterable[ToolDefinition],
        *,
        version: str = "1.0.0",
    ) -> int:
        """Register a plugin's tools as ``wairu/plugins/<plugin>/<tool>`` runes.

        Idempotent per tool name (first sight wins).  Policy overrides are
        applied to the definitions BEFORE rune creation so the rune carries
        the final policy.

        Returns:
            Number of newly cataloged tools.
        """
        return self._register(
            str(plugin_name), self._plugin_prefix, defs, version=version
        )

    def sync(self, source_label: str, defs: Iterable[Any]) -> list[Any]:
        """Register-on-first-sight for lazily-discovered source tools (MCP).

        Called by the dispatcher on EVERY aggregation; unseen tool names are
        cataloged (and registered as runes under ``wairu/mcp/...`` for MCP
        sources), already-seen names are skipped (idempotent; the first
        registration — the dispatcher's collision winner — stays the record).
        All definitions come back with catalog policy applied.

        Args:
            source_label: The tool source's label (``mcp:<server>`` for MCP).
            defs: The source's tool definitions for this aggregation.

        Returns:
            The definitions with catalog policy applied (same objects).
        """
        label = str(source_label)
        prefix = self._mcp_prefix if label.startswith("mcp") else self._plugin_prefix
        materialized = list(defs)
        self._register(label, prefix, materialized)
        return self.apply_catalog_policy(materialized)

    def _register(
        self,
        label: str,
        prefix: str,
        defs: Iterable[ToolDefinition],
        *,
        version: str = "1.0.0",
    ) -> int:
        with self._lock:
            fresh: list[ToolDefinition] = []
            for tool_def in defs:
                name = str(getattr(tool_def, "name", "") or "")
                if not name or name in self._entries:
                    continue  # first sight wins; shadowed names never re-register
                self._apply_policy_override(tool_def)
                fresh.append(tool_def)
            if not fresh:
                return 0

            rune_ids: list[Optional[str]] = [None] * len(fresh)
            if self._register_runes:
                rune_ids = list(self._register_runes_for(label, prefix, fresh, version))

            for tool_def, rune_id in zip(fresh, rune_ids, strict=True):
                if hasattr(tool_def, "rune_id"):
                    tool_def.rune_id = rune_id
                self._entries[str(tool_def.name)] = CatalogEntry(
                    rune_id=rune_id, definition=tool_def, source_label=label
                )
                if rune_id is not None:
                    self._handlers[rune_id] = getattr(tool_def, "handler", None)
            if self._register_runes:
                self._registrations.append((label, prefix, version, list(fresh)))
            logger.debug(
                "RuneCatalog: cataloged %d tool(s) from %s (runes=%s)",
                len(fresh),
                label,
                self._register_runes,
            )
            return len(fresh)

    def _register_runes_for(
        self,
        label: str,
        prefix: str,
        defs: list[ToolDefinition],
        version: str,
    ) -> list[Optional[str]]:
        """Create runtime runes on the shared instance; returns aligned ids."""
        from grimoire.bind.wairu import register_wairu_plugin_tools

        runes = register_wairu_plugin_tools(
            self._runtime.grimoire,
            defs,
            plugin_name=label,
            rune_id_prefix=prefix,
            version=version,
            tags=list(self._tool_tags),
            overwrite=self._overwrite,
        )
        return [str(rune.id) for rune in runes]

    # ------------------------------------------------------------------
    # Reload replay (risk register #5)
    # ------------------------------------------------------------------

    def _on_runtime_reload(self, _runtime: Any) -> None:
        """Replay every recorded registration after a layer reload.

        A reload rebuilds the composed view from disk, dropping in-memory
        runtime runes; the catalog is the source of record and re-registers
        them (policy was already applied at first registration).
        """
        with self._lock:
            replayed = 0
            for label, prefix, version, defs in self._registrations:
                try:
                    ids = self._register_runes_for(label, prefix, defs, version)
                except Exception as exc:
                    logger.warning(
                        "RuneCatalog reload replay failed for %s: %s", label, exc
                    )
                    continue
                for tool_def, rune_id in zip(defs, ids, strict=True):
                    entry = self._entries.get(str(tool_def.name))
                    if entry is not None:
                        entry.rune_id = rune_id
                    if rune_id is not None:
                        self._handlers[rune_id] = getattr(tool_def, "handler", None)
                replayed += len(defs)
            if replayed:
                logger.info(
                    "RuneCatalog: replayed %d runtime rune(s) after grimoire reload",
                    replayed,
                )
