# src/wairu/plugins/grimoire_runes.py
"""
Grimoire skills bridge (F8) — expose grimoire *runes* as tools on the bus.

This is the reverse direction of grimoire's own ``register_wairu_plugin_tools``
binder (which turns wairu plugin tools into runtime runes): here wairu
*consumes* the runes defined in a grimoire repository.

**Contract-only runes.**  A grimoire :class:`~grimoire.models.CommandSpec`
carries *no concrete executable binding* — only a JSON-schema-like contract
(params / returns / side_effects / ``risk_level``) plus an
``execution_target`` *hint* string (``"local"`` / ``"sandbox"`` / ``"remote"``)
consumed by grimoire's own sync/export adapters.  There is no argv, template,
or command line for wairu to run.  Per the F8 card, wairu therefore does **not**
invent an execution semantic grimoire does not define: runes are surfaced as
**descriptions** through a single read-only :data:`SKILL_DESCRIBE_TOOL` tool
(and the ``/skills`` REPL command), never as executable per-command tools.

:class:`RuneToolSource` implements the PR-1
:class:`~wairu.plugins.sources.ToolSource` protocol.  It lazily loads the
configured grimoire repository, and — when at least one rune is present —
offers one tool, ``skill_describe``, that lists rune contracts and renders a
command's OpenAI-style tool schema (via grimoire's own converters) so the model
can *understand* a skill and then accomplish it through its real, approval-gated
wairu tools.  The schema mapping + risk floor for a would-be executable command
is still computed by :func:`rune_command_to_definition` (``requires_approval=
True``, risk never below ``"medium"``) and reported in the description.

Gating: the source is built when ``[wairu.grimoire.skills] enabled`` is true
(default ``false``) — since W3 grimoire itself is always-on infrastructure,
so the legacy ``[wairu.grimoire] enabled`` master switch is ignored.
Sessions hand the source their SHARED composed instance (user overlay
included); a standalone ``repo_path`` load remains as the fallback for
direct construction.  A missing grimoire install, an unusable instance, or
a repo with no contract runes all degrade to an empty tool set after a
single warning — sessions keep working.

Config (see ``[wairu.grimoire.skills]`` in ``default_config.toml``)::

    [wairu.grimoire]
    user_repo_path = "~/my-grimoire"   # optional overlay (skills live here)

    [wairu.grimoire.skills]
    enabled = false        # master switch for rune-as-tool consumption
    tags = []              # optional rune tag filter
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from wairu.plugins.base import ToolDefinition

if TYPE_CHECKING:  # pragma: no cover - typing only
    from grimoire.models import Ritual, RuneSpec
    from grimoire.rituals.evaluator import RitualEvaluator
    from grimoire.store.repo import GrimoireRepo

logger = logging.getLogger(__name__)

# Separator between the rune id and the command name in a qualified tool name.
TOOL_NAME_SEPARATOR = "__"

# The single read-only introspection tool a rune source offers.
SKILL_DESCRIBE_TOOL = "skill_describe"

# Ordinal risk comparison; the floor a rune-derived tool is never allowed below.
_RISK_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}
_RISK_FLOOR = "medium"

# W3: rune-id namespaces that are NOT user skills — wairu's own runtime
# plugin/MCP registrations and llmcore's builtin tool contracts.
_EXCLUDED_RUNE_PREFIXES = ("wairu/plugins/", "wairu/mcp/", "llmcore/")

# Emit the "grimoire not installed" warning only once per process.
_import_warning_emitted = False


def rune_risk_floor(risk: Any) -> str:
    """Map a rune/command risk level to a wairu risk string, floored at medium.

    Rune-derived capabilities are potentially side-effecting, so a rune's own
    ``none``/``low`` classification is raised to ``"medium"``; ``high`` is
    preserved.  Accepts a :class:`~grimoire.models.RiskLevel` enum, a plain
    string, or ``None`` (unknown → the floor).

    Args:
        risk: A ``RiskLevel`` enum, a risk string, or ``None``.

    Returns:
        One of ``"medium"`` or ``"high"`` — never ``"none"`` or ``"low"``.
    """
    raw = getattr(risk, "value", risk)
    text = str(raw or "").strip().lower()
    order = _RISK_ORDER.get(text)
    if order is None or order < _RISK_ORDER[_RISK_FLOOR]:
        return _RISK_FLOOR
    return text


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class GrimoireSkillsConfig:
    """Parsed ``[wairu.grimoire]`` + ``[wairu.grimoire.skills]`` settings.

    Attributes:
        enabled: ``[wairu.grimoire.skills] enabled`` — the ONLY gate since
            W3 (the legacy master ``[wairu.grimoire] enabled`` switch is
            deprecated and ignored: grimoire is always-on infrastructure).
        repo_path: Standalone grimoire repository root — only consulted
            when no SHARED instance is provided to the source (legacy /
            direct construction); sessions pass the shared instance, whose
            layers already include the user overlay.
        tags: Optional rune tag filter applied when listing runes.
    """

    enabled: bool = False
    repo_path: str = ""
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_section(cls, grimoire_section: Any) -> GrimoireSkillsConfig:
        """Build the config from a ``[wairu.grimoire]`` mapping.

        Args:
            grimoire_section: The ``[wairu.grimoire]`` table (which nests a
                ``skills`` sub-table).  Anything malformed yields a disabled
                config — never an exception.

        Returns:
            The parsed config; ``enabled`` is ``skills.enabled`` alone (W3).
        """
        if not isinstance(grimoire_section, dict):
            return cls()

        skills = grimoire_section.get("skills", {})
        if not isinstance(skills, dict):
            skills = {}
        skills_enabled = bool(skills.get("enabled", False))

        repo_path = str(
            grimoire_section.get("user_repo_path")
            or grimoire_section.get("repo_path")
            or ""
        ).strip()

        raw_tags = skills.get("tags", [])
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []

        return cls(
            enabled=skills_enabled,
            repo_path=repo_path,
            tags=tags,
        )


def build_rune_sources(
    grimoire_section: Any, grimoire: Any | None = None
) -> list[RuneToolSource]:
    """Construct the :class:`RuneToolSource` list for a ``[wairu.grimoire]`` table.

    Nothing is loaded here (lazy load on first use), so session startup cost is
    zero and a broken config can never crash setup.  Never raises.

    Args:
        grimoire_section: The ``[wairu.grimoire]`` mapping.
        grimoire: The session's SHARED composed ``grimoire.Grimoire`` facade
            (W3).  When given, the source reads contract runes from it —
            filtered to exclude the runtime/internal namespaces
            (``wairu/plugins/``, ``wairu/mcp/``, ``llmcore/``) — instead of
            loading a standalone repo from ``repo_path``.

    Returns:
        A single-element list with the rune source when skills are enabled
        (and either a shared instance or a ``repo_path`` is available);
        ``[]`` otherwise.
    """
    try:
        config = GrimoireSkillsConfig.from_section(grimoire_section)
    except Exception as e:  # defensive: config parsing must never break sessions
        logger.warning("Grimoire skill source skipped: %s", e)
        return []
    if not config.enabled:
        return []
    if grimoire is not None:
        return [RuneToolSource(config, grimoire=grimoire)]
    if not config.repo_path:
        logger.info(
            "Grimoire skills enabled but no shared instance and no "
            "user_repo_path — skipped"
        )
        return []
    return [RuneToolSource(config)]


# ---------------------------------------------------------------------------
# Schema / risk mapping
# ---------------------------------------------------------------------------


def _qualified_tool_name(rune: Any, command: Any) -> str:
    """Namespaced ``<rune_id>__<command>`` name (``/`` → ``_`` in the id)."""
    rune_id = str(getattr(rune, "id", "") or "rune").replace("/", "_")
    return f"{rune_id}{TOOL_NAME_SEPARATOR}{getattr(command, 'name', '')}"


def rune_command_to_definition(
    rune: Any,
    command: Any,
    handler: Callable[..., Any],
) -> ToolDefinition:
    """Map one rune command to a wairu :class:`ToolDefinition` (schema + floors).

    Uses grimoire's own :func:`~grimoire.runes.schema.command_parameters_schema`
    for the parameter JSON Schema.  Approval is always required and the risk
    level is the command's (falling back to the rune's) risk raised to the
    :func:`rune_risk_floor` — never below ``"medium"``.

    Because runes are contract-only (see the module docstring), the returned
    definition is used to *describe* a capability, not to execute it: the
    ``handler`` is a fallback that raises rather than running anything.

    Args:
        rune: The owning :class:`~grimoire.models.RuneSpec`.
        command: The :class:`~grimoire.models.CommandSpec` to map.
        handler: Async fallback handler bound to the tool name.

    Returns:
        The mapped definition, named ``<rune_id>__<command>``.
    """
    from grimoire.runes.schema import command_parameters_schema

    parameters = command_parameters_schema(command)
    risk = rune_risk_floor(
        getattr(command, "risk_level", None) or getattr(rune, "risk_level", None)
    )
    description = (
        getattr(command, "summary", None)
        or f"{getattr(rune, 'name', getattr(rune, 'id', 'rune'))}: {getattr(command, 'name', '')}"
    )
    permissions = [
        str(getattr(p, "value", p)) for p in (getattr(rune, "permissions", None) or [])
    ]
    execution_target = str(getattr(command, "execution_target", None) or "grimoire")
    return ToolDefinition(
        name=_qualified_tool_name(rune, command),
        description=str(description),
        parameters=parameters,
        handler=handler,
        requires_approval=True,
        risk_level=risk,
        idempotent=False,
        permissions=permissions,
        execution_target=execution_target,
        tags=["grimoire", "skill", str(getattr(rune, "id", "") or "")],
    )


def _command_detail(rune: Any, command: Any) -> dict[str, Any]:
    """Render one command as a JSON-serialisable contract descriptor."""
    definition = rune_command_to_definition(rune, command, _describe_only_handler)
    detail: dict[str, Any] = {
        "tool_name": definition.name,
        "command": str(getattr(command, "name", "")),
        "description": definition.description,
        "parameters": definition.parameters,
        "risk_level": definition.risk_level,
        "requires_approval": definition.requires_approval,
        "execution_target": definition.execution_target,
    }
    side_effects = [str(s) for s in (getattr(command, "side_effects", None) or [])]
    if side_effects:
        detail["side_effects"] = side_effects
    returns = getattr(command, "returns", None)
    if returns is not None:
        try:
            detail["returns"] = returns.model_dump(exclude_none=True)
        except Exception:  # pragma: no cover - non-pydantic returns
            detail["returns"] = {"type": str(getattr(returns, "type", "object"))}
    return detail


async def _describe_only_handler(**_kwargs: Any) -> Any:
    """Fallback handler for a contract-only rune command (never executes)."""
    raise LookupError(
        "Grimoire runes are contract-only and cannot be executed directly; "
        "use skill_describe to inspect the contract and act through your tools."
    )


_CONTRACT_NOTE = (
    "Contract-only skills: these describe capabilities. There is no executable "
    "binding — accomplish the skill through your available (approval-gated) "
    "wairu tools."
)


# ---------------------------------------------------------------------------
# RuneToolSource
# ---------------------------------------------------------------------------


class RuneToolSource:
    """A :class:`~wairu.plugins.sources.ToolSource` backed by a grimoire repo.

    Lazily loads the grimoire repository on first use.  When it holds at least
    one rune it offers exactly one tool, ``skill_describe`` — a read-only
    introspection tool over the rune contracts.  A missing grimoire install, an
    unreadable repo, or a repo with no runes degrades the source to an empty
    tool set after a single warning.

    Args:
        config: The parsed :class:`GrimoireSkillsConfig`.
    """

    name = "grimoire-skills"

    def __init__(
        self, config: GrimoireSkillsConfig, grimoire: Any | None = None
    ) -> None:
        self._config = config
        # W3: the session's SHARED composed facade (None = legacy standalone
        # repo_path loading).  Contract runes are read from its composite
        # view, filtered to exclude the runtime/internal namespaces.
        self._shared = grimoire
        # Lifecycle: "new" → "loaded" | "empty" | "failed" → "closed".
        self._state = "new"
        self._lock = threading.Lock()
        self._repo: GrimoireRepo | None = None

    @property
    def config(self) -> GrimoireSkillsConfig:
        """The parsed configuration."""
        return self._config

    @property
    def state(self) -> str:
        """Lifecycle state: ``new``, ``loaded``, ``empty``, ``failed``, ``closed``."""
        return self._state

    @property
    def repo(self) -> GrimoireRepo | None:
        """The loaded grimoire repo (``None`` until first use / on failure)."""
        return self._repo

    # -- ToolSource protocol -------------------------------------------------

    def cached_tool_definitions(self) -> list[ToolDefinition] | None:
        """Inspect the already-loaded Rune repository without initiating discovery."""
        if self._state not in {"loaded", "empty"}:
            return None
        return [self._skill_describe_definition()] if self.list_runes() else []

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Offer ``skill_describe`` when the repo has runes; ``[]`` otherwise."""
        if not self._ensure_loaded():
            return []
        if not self.list_runes():
            return []
        return [self._skill_describe_definition()]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute ``skill_describe`` (the only tool this source offers)."""
        loaded = await asyncio.to_thread(self._ensure_loaded)
        if not loaded:
            raise LookupError("Grimoire skills are unavailable (repo failed to load)")
        if tool_name != SKILL_DESCRIBE_TOOL:
            raise LookupError(f"Tool {tool_name!r} not offered by {self.name}")
        rune_id = str((arguments or {}).get("rune_id") or "").strip()
        command = str((arguments or {}).get("command") or "").strip()
        return self._describe(rune_id, command)

    async def close(self) -> None:
        """Release the in-memory repo (idempotent)."""
        with self._lock:
            self._repo = None
            self._state = "closed"

    # -- Accessors used by the /skills command -------------------------------

    def list_runes(self) -> list[RuneSpec]:
        """List CONTRACT runes (tag-filtered), or ``[]`` when unavailable.

        Runtime/internal namespaces are excluded (W3): wairu's own plugin
        and MCP runes (``wairu/plugins/``, ``wairu/mcp/``) are execution
        bridges, and ``llmcore/`` runes are the engine's builtin tool
        contracts — none of them are user skills.
        """
        if self._repo is None:
            return []
        try:
            runes = self._repo.list_runes(tags=self._config.tags or None)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Grimoire list_runes failed: %s", e)
            return []
        return [
            rune
            for rune in runes
            if not str(getattr(rune, "id", "")).startswith(_EXCLUDED_RUNE_PREFIXES)
        ]

    def list_rituals(self) -> list[Ritual]:
        """List rituals, or ``[]`` when the repo is unavailable."""
        if self._repo is None:
            return []
        try:
            return self._repo.list_rituals()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Grimoire list_rituals failed: %s", e)
            return []

    def get_ritual(self, ritual_id: str) -> Ritual | None:
        """Look up a ritual by id, or ``None`` when missing/unavailable."""
        if self._repo is None:
            return None
        try:
            return self._repo.get_ritual(ritual_id)
        except Exception:
            return None

    def get_rune(self, rune_id: str) -> RuneSpec | None:
        """Look up a CONTRACT rune by id, or ``None`` when missing/excluded."""
        if self._repo is None:
            return None
        if str(rune_id).startswith(_EXCLUDED_RUNE_PREFIXES):
            return None
        try:
            return self._repo.get_rune(rune_id)
        except Exception:
            return None

    def ritual_evaluator(self) -> RitualEvaluator | None:
        """Build a :class:`RitualEvaluator` for the loaded repo, or ``None``."""
        if self._repo is None:
            return None
        try:
            from grimoire.rituals.evaluator import RitualEvaluator

            return RitualEvaluator(self._repo)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Grimoire ritual evaluator unavailable: %s", e)
            return None

    # -- Loading & description ------------------------------------------------

    def _ensure_loaded(self) -> bool:
        """Load the grimoire repo on first use; degrade (one warning) on failure.

        Returns:
            True when a repo is loaded and usable.
        """
        global _import_warning_emitted
        with self._lock:
            if self._state in ("loaded", "empty"):
                return True
            if self._state in ("failed", "closed"):
                return False
            if self._shared is not None:
                # W3: read the session's shared composed instance — its
                # layers already include the user overlay; nothing to load.
                try:
                    self._repo = getattr(self._shared, "repo", None) or self._shared
                    rune_count = len(self.list_runes())
                except Exception as e:
                    logger.warning(
                        "Grimoire skills: shared instance unusable (%s) — "
                        "rune tools skipped",
                        e,
                    )
                    self._state = "failed"
                    return False
                self._state = "loaded" if rune_count else "empty"
                logger.info(
                    "Grimoire skills reading the shared instance: %d contract rune(s)",
                    rune_count,
                )
                return True
            try:
                from grimoire.store.repo import GrimoireRepo
            except ImportError:
                if not _import_warning_emitted:
                    _import_warning_emitted = True
                    logger.warning(
                        "Grimoire skills are enabled but the 'grimoire' package "
                        "is not installed — rune tools are unavailable."
                    )
                self._state = "failed"
                return False
            try:
                path = Path(self._config.repo_path).expanduser()
                self._repo = GrimoireRepo.load(path)
            except Exception as e:
                logger.warning(
                    "Grimoire repo %r failed to load (%s: %s) — rune tools skipped",
                    self._config.repo_path,
                    type(e).__name__,
                    e,
                )
                self._state = "failed"
                return False
            rune_count = len(self.list_runes())
            self._state = "loaded" if rune_count else "empty"
            logger.info(
                "Grimoire skills loaded from %s: %d rune(s), %d ritual(s)",
                self._config.repo_path,
                rune_count,
                len(self.list_rituals()),
            )
            return True

    def _skill_describe_definition(self) -> ToolDefinition:
        """The read-only ``skill_describe`` tool definition."""
        return ToolDefinition(
            name=SKILL_DESCRIBE_TOOL,
            description=(
                "Describe grimoire skill contracts (runes). Call with no "
                "arguments to list every available skill; pass 'rune_id' for a "
                "skill's command contracts and JSON schemas, and 'command' to "
                "narrow to one command. Read-only: this returns descriptions "
                "only — grimoire runes carry no executable binding, so act on a "
                "skill through your own approval-gated tools."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "rune_id": {
                        "type": "string",
                        "description": "Skill (rune) id to describe; omit to list all.",
                    },
                    "command": {
                        "type": "string",
                        "description": "Command within the rune to narrow to (optional).",
                    },
                },
            },
            handler=self._make_describe_handler(),
            requires_approval=False,
            risk_level="low",
            idempotent=True,
            execution_target="grimoire",
            tags=["grimoire", "skill", "describe"],
        )

    def _make_describe_handler(self) -> Callable[..., Any]:
        """Bind an async handler routing through :meth:`execute`."""

        async def _handler(**kwargs: Any) -> Any:
            return await self.execute(SKILL_DESCRIBE_TOOL, kwargs)

        return _handler

    def _describe(self, rune_id: str, command: str) -> dict[str, Any]:
        """Build the ``skill_describe`` result payload."""
        runes = self.list_runes()
        if not rune_id:
            return {
                "skills": [
                    {
                        "rune_id": str(r.id),
                        "name": str(r.name),
                        "description": str(getattr(r, "description", None) or ""),
                        "risk_level": rune_risk_floor(getattr(r, "risk_level", None)),
                        "permissions": [
                            str(getattr(p, "value", p))
                            for p in (getattr(r, "permissions", None) or [])
                        ],
                        "commands": [str(c.name) for c in getattr(r, "commands", [])],
                        "tags": [str(t) for t in (getattr(r, "tags", None) or [])],
                    }
                    for r in runes
                ],
                "note": _CONTRACT_NOTE,
            }

        rune = self.get_rune(rune_id)
        if rune is None:
            return {
                "error": f"Unknown skill (rune) {rune_id!r}",
                "available": [str(r.id) for r in runes],
            }

        commands = list(getattr(rune, "commands", []))
        if command:
            match = rune.get_command(command)
            if match is None:
                return {
                    "error": f"Unknown command {command!r} in rune {rune_id!r}",
                    "available": [str(c.name) for c in commands],
                }
            commands = [match]

        return {
            "rune_id": str(rune.id),
            "name": str(rune.name),
            "description": str(getattr(rune, "description", None) or ""),
            "permissions": [
                str(getattr(p, "value", p)) for p in (getattr(rune, "permissions", None) or [])
            ],
            "commands": [_command_detail(rune, c) for c in commands],
            "note": _CONTRACT_NOTE,
        }

    def __repr__(self) -> str:
        return (
            f"<RuneToolSource repo={self._config.repo_path!r} state={self._state!r} "
            f"runes={len(self.list_runes())}>"
        )


__all__ = [
    "SKILL_DESCRIBE_TOOL",
    "TOOL_NAME_SEPARATOR",
    "GrimoireSkillsConfig",
    "RuneToolSource",
    "build_rune_sources",
    "rune_command_to_definition",
    "rune_risk_floor",
]
