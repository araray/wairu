# src/wairu/long_term_memory.py
"""
Long-term memory (F6) — opt-in cross-session memory backed by semantiscan.

Wairu's long-term memory is a thin, namespace-scoped facade over semantiscan's
four-tier :class:`~semantiscan.memory.service.MemoryService`, obtained via
``SemantiscanAPI.from_llmcore(llmcore, auto_memory=True)`` (the canonical
construction path — S-1).  Everything here is **opt-in and conservative**:

* Disabled by default (``[wairu.memory] long_term = false``).  When disabled
  or when semantiscan is not installed, no tools are advertised, nothing is
  written, and no context is injected.
* All failures degrade silently (debug/warning logs) — long-term memory must
  never break a session.

Config (``[wairu.memory]``)::

    long_term = false      # master switch for cross-session memory
    namespace = "wairu"    # named scope; "auto" = current directory name
    # scope = "project"     # isolate by owner, checkout, and purpose
    # purpose = "coding"
    recall_top_k = 3       # memories injected per turn/iteration
    [wairu.memory.metastore]           # passthrough to semantiscan's factory
    # backend = "sqlite"               # or "postgres"
    # sqlite_path = "~/.llmcore/metastore.db"
    [wairu.memory.memory]              # optional MemoryService tuning passthrough

Named namespaces live under the ``wairu`` tenant. Project scopes live under
the ``wairu-project`` tenant, with the scope digest as the workspace ID.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from socket import gethostname
from typing import Any

from wairu.sessions.memory_recall import (
    MemoryRecall,
    finite_score,
    format_recall_block,
    recall_observation,
)
from wairu.workspace_instructions import instruction_scope

logger = logging.getLogger(__name__)

#: Fixed tenant for all wairu-owned memories (isolates wairu's collections).
MEMORY_TENANT = "wairu"
PROJECT_MEMORY_TENANT = "wairu-project"


def local_memory_principal() -> list:
    return ["local", gethostname(), str(Path.home().resolve()), os.getuid() if hasattr(os, "getuid") else None]


#: Default number of memories recalled per turn/iteration.
DEFAULT_RECALL_TOP_K = 3

#: Cap on stored memory text (keeps episodes/prompt injection bounded).
MAX_MEMORY_TEXT_CHARS = 4000

_NAMESPACE_SAFE = re.compile(r"[^a-z0-9_-]+")
_SCOPE_LABEL = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")


def _sanitize_namespace(value: str) -> str:
    """Normalize a namespace to a collection-safe slug (fallback: ``wairu``)."""
    slug = _NAMESPACE_SAFE.sub("_", str(value).strip().lower()).strip("_")
    return slug[:48] or "wairu"


@dataclass(frozen=True)
class MemoryScope:
    tenant: str
    namespace: str
    purpose: str | None = None


@dataclass(frozen=True)
class DraftMemory:
    basis: str
    block: str = ""
    selected_items: int = 0

    def report(self, slot: str) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "selected_items": self.selected_items,
            "placement": slot if self.block else None,
        }


@dataclass(frozen=True)
class LongTermMemoryConfig:
    """Parsed ``[wairu.memory]`` section (missing section → all defaults)."""

    enabled: bool = False
    namespace: str = "wairu"
    recall_top_k: int = DEFAULT_RECALL_TOP_K
    metastore: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    scope: str = "namespace"
    owner: str | None = None
    purpose: str = "coding"
    _bound_scope: MemoryScope | None = field(default=None, repr=False)

    @classmethod
    def from_section(cls, section: Any) -> "LongTermMemoryConfig":
        """Build from a raw ``[wairu.memory]`` section dict (tolerant)."""
        if not isinstance(section, dict):
            return cls()
        try:
            top_k = max(1, int(section.get("recall_top_k", DEFAULT_RECALL_TOP_K)))
        except (TypeError, ValueError):
            top_k = DEFAULT_RECALL_TOP_K
        metastore = section.get("metastore")
        memory = section.get("memory")
        scope = section.get("scope", "namespace")
        if scope not in ("namespace", "project"):
            raise ValueError("Memory scope must be 'namespace' or 'project'")
        if scope != "project" and {"owner", "purpose"} & section.keys():
            raise ValueError("Memory owner and purpose require scope = 'project'")
        for name in ("owner", "purpose"):
            if name in section and (not isinstance(section[name], str) or not _SCOPE_LABEL.fullmatch(section[name])):
                raise ValueError(f"Memory {name} must be a lowercase label")
        return cls(
            enabled=bool(section.get("long_term", False)),
            namespace=str(section.get("namespace", "wairu") or "wairu"),
            recall_top_k=top_k,
            metastore=dict(metastore) if isinstance(metastore, dict) else {},
            memory=dict(memory) if isinstance(memory, dict) else {},
            scope=scope, owner=section.get("owner"), purpose=section.get("purpose", "coding"),
        )

    def bind_project(self, workspace: Path) -> "LongTermMemoryConfig":
        """Freeze a session's checkout before the lazy backend is opened."""
        if self.enabled and self.scope == "project" and self._bound_scope is None:
            return replace(self, _bound_scope=self.resolved_scope(workspace))
        return self

    def resolved_scope(self, workspace: Path | None = None) -> MemoryScope:
        if self._bound_scope is not None:
            return self._bound_scope
        if self.scope == "namespace":
            return MemoryScope(MEMORY_TENANT, self._named_namespace())
        if self.scope != "project":
            raise ValueError("Invalid memory scope")
        root, _ = instruction_scope(workspace if workspace is not None else Path.cwd())
        owner = ["configured", self.owner] if self.owner else local_memory_principal()
        key = json.dumps([owner, str(root), self.purpose], ensure_ascii=True, separators=(",", ":"))
        return MemoryScope(PROJECT_MEMORY_TENANT, f"p-{sha256(key.encode()).hexdigest()[:40]}", self.purpose)

    def resolved_namespace(self) -> str:
        """The effective workspace namespace."""
        return self.resolved_scope().namespace

    def _named_namespace(self) -> str:
        name = self.namespace.strip()
        if name.lower() in ("auto", "per-project", "per_project"):
            try:
                name = Path.cwd().name
            except Exception:
                name = "wairu"
        return _sanitize_namespace(name or "wairu")

    def semantiscan_config(self) -> dict[str, Any] | None:
        """Config dict passed through to ``SemantiscanAPI.from_llmcore``."""
        config: dict[str, Any] = {}
        if self.metastore:
            config["metastore"] = dict(self.metastore)
        if self.memory:
            config["memory"] = dict(self.memory)
        return config or None


def load_long_term_memory_config(config_path: Any = None) -> LongTermMemoryConfig:
    """Load ``[wairu.memory]`` from the packaged default + user/explicit config.

    Mirrors the runtime-config resolution used elsewhere (packaged default
    config overlaid with ``config_path`` or ``~/.config/wairu/config.toml``).
    Best-effort: any failure returns the disabled default config.
    """
    try:
        try:
            import tomllib
        except ImportError:  # pragma: no cover - Python < 3.11
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]

        from wairu.config import get_user_config_path, load_default_config

        config = load_default_config()
        path = Path(config_path) if config_path else get_user_config_path()
        if path.exists():
            with path.open("rb") as file:
                overlay = tomllib.load(file)
            wairu_overlay = overlay.get("wairu")
            if isinstance(wairu_overlay, dict) and isinstance(config.get("wairu"), dict):
                merged = dict(config["wairu"])
                merged.update(wairu_overlay)
                config["wairu"] = merged
            elif isinstance(wairu_overlay, dict):
                config["wairu"] = wairu_overlay
        wairu_section = config.get("wairu", {})
        section = wairu_section.get("memory", {}) if isinstance(wairu_section, dict) else {}
        return LongTermMemoryConfig.from_section(section)
    except Exception as e:
        logger.debug("Long-term memory config load failed (disabled): %s", e)
        return LongTermMemoryConfig()


def _recall_query(text: str, scope: MemoryScope, limit: int):
    from semantiscan.memory.models import MemoryQuery

    return MemoryQuery(text=text, limit=max(1, min(100, int(limit))),
                       tenant_id=scope.tenant, workspace_id=scope.namespace)


def _owns_memory(scope: MemoryScope, item: Any) -> bool:
    return getattr(item, "tenant_id", None) == scope.tenant and getattr(item, "workspace_id", None) == scope.namespace


async def preview_local_memory(client, config: LongTermMemoryConfig, query: str) -> DraftMemory:
    if config.metastore.get("backend", "sqlite") != "sqlite":
        return DraftMemory("deferred")
    if not config.enabled or not query.strip():
        return DraftMemory("unavailable")
    try:
        from semantiscan.memory.factory import preview_sqlite_memory

        scope = config.resolved_scope()
        response = await preview_sqlite_memory(
            _recall_query(query.strip(), scope, config.recall_top_k), config.semantiscan_config(),
        )
        vector = client.get_runtime_config("storage.vector")
    except Exception as exc:
        logger.debug("Local draft memory preview unavailable (%s)", type(exc).__name__)
        return DraftMemory("unavailable")
    memories = [{"text": row.item.text} for row in response.results
                if _owns_memory(scope, row.item) and row.item.text.strip()]
    if vector.get("type"):
        return DraftMemory("sqlite_lexical_fallback", selected_items=len(memories))
    return DraftMemory("sqlite_lexical", format_recall_block(memories), len(memories))


class LongTermMemory:
    """Namespace-scoped facade over a semantiscan ``MemoryService``.

    Args:
        service: A semantiscan ``MemoryService`` (or a compatible fake in
            tests) exposing ``add`` / ``search`` / ``get`` / ``forget``.
        namespace: Workspace scope for every read and write.
        api: Optional owning ``SemantiscanAPI`` — closed by :meth:`close`.
        recall_top_k: Default number of memories for pre-turn recall
            injection (``[wairu.memory] recall_top_k``).
        scope: Optional resolved tenant and workspace binding.
    """

    def __init__(
        self,
        service: Any,
        *,
        namespace: str = "wairu",
        api: Any = None,
        recall_top_k: int = DEFAULT_RECALL_TOP_K,
        scope: MemoryScope | None = None,
    ) -> None:
        self._service = service
        self._api = api
        self.scope = scope or MemoryScope(MEMORY_TENANT, _sanitize_namespace(namespace))
        self.namespace = self.scope.namespace
        self.recall_top_k = max(1, int(recall_top_k))

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    async def from_llmcore(
        cls,
        llmcore: Any,
        config: LongTermMemoryConfig,
    ) -> "LongTermMemory | None":
        """Build from an initialised LLMCore instance (canonical S-1 path).

        Returns ``None`` (never raises) when disabled, semantiscan is
        missing, or the MemoryService cannot be built.
        """
        if llmcore is None or not config.enabled:
            return None
        try:
            from semantiscan.api import SemantiscanAPI
        except ImportError:
            logger.debug("Long-term memory unavailable: semantiscan is not installed")
            return None
        try:
            scope = config.resolved_scope()
            api = SemantiscanAPI.from_llmcore(
                llmcore,
                auto_memory=True,
                config=config.semantiscan_config(),
            )
        except Exception as e:
            logger.warning("Long-term memory disabled: SemantiscanAPI build failed: %s", e)
            return None
        service = getattr(api, "_memory_service", None)
        if service is None:
            logger.warning("Long-term memory disabled: MemoryService could not be auto-built")
            try:
                await api.close()
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("SemantiscanAPI close failed: %s", e)
            return None
        return cls(
            service,
            scope=scope,
            api=api,
            recall_top_k=config.recall_top_k,
        )

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    async def store(
        self,
        text: str,
        *,
        tags: list[str] | None = None,
        importance: float | None = None,
        tier: str = "semantic",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one memory item; returns ``{"id", "stored"}``."""
        from semantiscan.memory.models import MemoryItem, MemoryKind, MemorySource, MemoryTier

        body = str(text or "").strip()
        if not body:
            return {"error": "memory text must be a non-empty string", "stored": False}
        if importance is not None:
            importance = min(1.0, max(0.0, float(importance)))
        item = MemoryItem(
            text=body[:MAX_MEMORY_TEXT_CHARS],
            kind=MemoryKind.LONG_TERM,
            tier=MemoryTier(tier.lower()) if isinstance(tier, str) else tier,
            source=MemorySource.AGENT,
            tags=list(tags or []),
            importance=importance if importance is not None else 0.5,
            session_id=session_id,
            tenant_id=self.scope.tenant,
            workspace_id=self.namespace,
        )
        stored = await self._service.add(item)
        return {
            "id": getattr(stored, "entity_id", None) or getattr(stored, "id", ""),
            "stored": True,
            "tier": str(getattr(stored, "tier", tier)),
            "namespace": self.namespace,
        }

    async def recall(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Semantic search scoped to this namespace; list of plain dicts."""
        return (await self.recall_with_explanation(query, top_k=top_k)).memories

    async def recall_with_explanation(self, query: str, *, top_k: int, preview: bool = False) -> MemoryRecall:
        """Project the actual scored results and the bounded context they can supply."""
        text = str(query or "").strip()
        if not text:
            return MemoryRecall([], None)
        search = getattr(self._service, "preview_search", None) if preview else self._service.search
        if not callable(search):
            raise ValueError("Read-only explanations require Semantiscan with preview search support")
        request = _recall_query(text, self.scope, top_k)
        response = await search(request)
        results = getattr(response, "results", None) or []
        recalled = []
        evidence = []
        for rank, result in enumerate(results[:request.limit], 1):
            item = getattr(result, "item", None)
            if not self._owns(item):
                continue
            entry = self._item_to_dict(item)
            entry["score"] = round(finite_score(getattr(result, "score", None)) or 0.0, 4)
            recalled.append(entry)
            evidence.append((rank, item, result, entry))
        return MemoryRecall(recalled, recall_observation(
            request, response, evidence, mode="preview" if preview else "automatic",
        ))

    def _owns(self, item: Any) -> bool:
        return _owns_memory(self.scope, item)

    async def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Most recently created memories in this namespace (newest first).

        The natural-key prefix narrows the scan. Hydrated scope and the
        service's recall policy govern what can be shown.
        """
        limit = max(1, int(limit))
        meta = getattr(self._service, "meta_store", None)
        if meta is None:
            return []
        prefix = f"memory_item://{self.scope.tenant}/{self.namespace}/"
        entities = await meta.search_entities(
            entity_type="memory_item", text=prefix, limit=limit * 5
        )
        is_recallable = getattr(self._service, "is_recallable", None)
        items = []
        for entity in entities or []:
            entity_id = entity.get("entity_id") if isinstance(entity, dict) else None
            if not entity_id:
                continue
            natural_key = str(entity.get("natural_key") or "")
            if natural_key and not natural_key.startswith(prefix):
                continue
            item = await self._service.get(entity_id)
            if not self._owns(item):
                continue
            metadata = getattr(item, "metadata", None) or {}
            if metadata.get("tombstoned"):
                continue
            if callable(is_recallable) and not await is_recallable(item):
                continue
            items.append(item)
        items.sort(key=lambda i: str(getattr(i, "created_at", "") or ""), reverse=True)
        return [self._item_to_dict(item) for item in items[:limit]]

    async def forget(self, entity_id: str, *, hard: bool = False) -> bool:
        """Tombstone a memory from this namespace."""
        item = await self._service.get(str(entity_id))
        if not self._owns(item):
            return False
        return bool(await self._service.forget(getattr(item, "entity_id", None) or str(entity_id), hard=hard))

    async def forget_with_receipt(self, entity_id: str) -> dict[str, Any]:
        """Forget through the scoped producer when it can verify cleanup."""
        forget = getattr(self._service, "forget_with_receipt", None)
        if callable(forget):
            receipt = await forget(str(entity_id), tenant_id=self.scope.tenant, workspace_id=self.namespace)
            return receipt.model_dump(mode="json")
        if await self.forget(entity_id):
            return {"status": "legacy"}
        return {"status": "not_found"}

    async def close(self) -> None:
        """Release backend resources (owning API facade or bare service)."""
        target = self._api if self._api is not None else self._service
        close = getattr(target, "close", None)
        if callable(close):
            try:
                await close()
            except Exception as e:
                logger.debug("Long-term memory close failed: %s", e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _item_to_dict(item: Any) -> dict[str, Any]:
        """Flatten a MemoryItem to the JSON-safe dict surfaced to tools/UI."""
        created_at = getattr(item, "created_at", None)
        tier = getattr(item, "tier", "")
        return {
            "id": getattr(item, "entity_id", None) or getattr(item, "id", ""),
            "text": str(getattr(item, "text", "") or ""),
            "tags": list(getattr(item, "tags", None) or []),
            "tier": str(getattr(tier, "value", tier) or ""),
            "importance": float(getattr(item, "importance", 0.5) or 0.0),
            "session_id": getattr(item, "session_id", None),
            "created_at": (
                created_at.isoformat() if hasattr(created_at, "isoformat") else created_at
            ),
        }


# ---------------------------------------------------------------------------
# Session integration helpers
# ---------------------------------------------------------------------------


async def long_term_memory_from_registry(plugin_registry: Any) -> LongTermMemory | None:
    """Fetch the session-shared :class:`LongTermMemory` from the memory plugin.

    The built-in memory plugin owns the (lazily built) service for the
    session; REPL and fly seams share it through this helper.  Returns
    ``None`` (never raises) when the plugin is missing, long-term memory is
    disabled, or the build failed.
    """
    if plugin_registry is None:
        return None
    try:
        plugin = plugin_registry.get("memory")
    except Exception:
        return None
    getter = getattr(plugin, "get_long_term_memory", None)
    if not callable(getter):
        return None
    try:
        return await getter()
    except Exception as e:
        logger.debug("Long-term memory unavailable via plugin registry: %s", e)
        return None


async def preview_memory_from_registry(registry: Any, query: str) -> DraftMemory:
    try:
        plugin = registry.get("memory") if registry is not None else None
        preview = getattr(plugin, "preview_long_term_memory", None)
        if callable(preview):
            return await preview(query)
    except Exception as exc:
        logger.debug("Draft memory plugin unavailable (%s)", type(exc).__name__)
    return DraftMemory("unavailable")


async def prepare_turn_recall(memory: Any, query: str) -> tuple[str, dict | None]:
    """Return the exact block and the result of its single automatic lookup."""
    if isinstance(memory, LongTermMemory):
        selection = await memory.recall_with_explanation(query, top_k=memory.recall_top_k)
        return format_recall_block(selection.memories), selection.observation
    results = await memory.recall(query, top_k=memory.recall_top_k)
    return format_recall_block(results), None


def build_episode_text(
    *,
    goal: str,
    outcome: str,
    tools_used: list[str] | None = None,
    session_id: str = "",
    turn_count: int = 0,
) -> str:
    """Compose the structured episodic-memory text for one finished session.

    MVP: plain structured concatenation — no LLM summarization.
    """
    goal_line = " ".join(str(goal or "").split())[:500] or "(no goal recorded)"
    outcome_line = " ".join(str(outcome or "").split())[:700] or "(no outcome recorded)"
    parts = [
        f"Session episode {session_id or 'unknown'} ({max(0, int(turn_count))} turn(s)).",
        f"Goal: {goal_line}",
        f"Outcome: {outcome_line}",
    ]
    names = sorted({str(name) for name in (tools_used or []) if str(name).strip()})
    if names:
        parts.append(f"Tools used: {', '.join(names)}")
    return "\n".join(parts)


async def capture_episode(
    memory: LongTermMemory | None,
    *,
    goal: str,
    outcome: str,
    tools_used: list[str] | None = None,
    session_id: str = "",
    turn_count: int = 0,
) -> bool:
    """Store one episodic memory for a finished session (guarded, silent).

    Guards: long-term memory available AND the session had at least one
    real turn.  Returns ``True`` only when an episode was stored.
    """
    if memory is None or turn_count < 1:
        return False
    try:
        text = build_episode_text(
            goal=goal,
            outcome=outcome,
            tools_used=tools_used,
            session_id=session_id,
            turn_count=turn_count,
        )
        result = await memory.store(
            text,
            tags=["episode", "session"],
            tier="episodic",
            session_id=session_id or None,
        )
        return bool(result.get("stored"))
    except Exception as e:
        logger.debug("Episodic memory capture failed: %s", e)
        return False


__all__ = [
    "DEFAULT_RECALL_TOP_K",
    "MEMORY_TENANT",
    "LongTermMemory",
    "LongTermMemoryConfig",
    "build_episode_text",
    "capture_episode",
    "format_recall_block",
    "load_long_term_memory_config",
    "long_term_memory_from_registry",
]
