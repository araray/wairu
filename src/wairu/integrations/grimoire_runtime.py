# src/wairu/integrations/grimoire_runtime.py
"""
Shared Grimoire control-plane runtime (W0, plan §3.2).

Wairu composes ONE layered :class:`grimoire.Grimoire` instance per process
surface (fly session / REPL / headless turn) and passes it into
``LLMCore.create(grimoire_instance=...)`` so llmcore's prompt registry, the
wairu prompt renders, and runtime rune registration all read the SAME
composed view::

    llmcore-builtin  <  wairu-core  <  user     (highest precedence wins)

* ``llmcore-builtin`` — llmcore's packaged pack (all Darwin/cognitive
  prompts + builtin tool runes), located via
  :func:`llmcore.grimoire_runtime.bundled_pack_path`.
* ``wairu-core`` — wairu's packaged pack (``src/wairu/prompts``): every
  wairu model-facing prompt as a spell.
* ``user`` — optional writable overlay from ``[wairu.grimoire]
  user_repo_path`` (scaffolded when missing); deleting an override
  un-shadows the bundled spell.

Failure semantics are **fail-loud** (locked design decision): the bundled
packs always load, and a configured user overlay that cannot load or that
breaks a required spell raises :class:`~wairu.exceptions.ConfigurationError`
at startup naming the spell and the winning layer — never a silent
fallback.  A missing ``grimoire``/``llmcore`` install raises ``ImportError``
unchanged (broken environment, not a config issue).
"""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from wairu.exceptions import ConfigurationError, GrimoireStartupError
from wairu.sessions import signals
from wairu.sessions.session_redaction import redact_known_secrets

if TYPE_CHECKING:
    from grimoire.models import SkillDoc

logger = logging.getLogger(__name__)

__all__ = [
    "LLMCORE_LAYER",
    "REQUIRED_SPELLS",
    "USER_LAYER",
    "WAIRU_LAYER",
    "GrimoireRuntime",
    "RequiredSpell",
    "build_grimoire_runtime",
    "bundled_runtime",
]

#: Layer names of the composed control plane (ascending precedence).
LLMCORE_LAYER = "llmcore-builtin"
WAIRU_LAYER = "wairu-core"
USER_LAYER = "user"

#: Control tokens passed into token-bearing spells as conjure variables —
#: sourced from :mod:`wairu.sessions.signals` (W1) so the prompts that
#: instruct the tokens and the regexes that parse them cannot drift.
TOKEN_VARS: dict[str, str] = {
    "goal_complete_token": signals.GOAL_COMPLETE,
    "needs_escalation_token": signals.NEEDS_ESCALATION,
}


@dataclass(frozen=True)
class RequiredSpell:
    """One required wairu spell id with representative render variables."""

    spell_id: str
    sample_vars: dict[str, str] = field(default_factory=dict)
    system: bool = False


#: Every spell id wairu consumes.  THE single source of truth: startup
#: validation renders each one against the composed layers (a user override
#: that breaks any of them aborts startup), and the pack-completeness test
#: gates the bundled ``wairu-core`` pack on the same manifest.
REQUIRED_SPELLS: tuple[RequiredSpell, ...] = (
    RequiredSpell("wairu/headless/system", system=True),
    RequiredSpell("wairu/tools/native_guidance", system=True),
    RequiredSpell("wairu/headless/response_schema", {"schema": '{"type":"object"}'}),
    RequiredSpell("wairu/headless/response_repair"),
    RequiredSpell("wairu/council/independent_review", system=True),
    RequiredSpell("wairu/council/facilitate", system=True),
    RequiredSpell("wairu/repl/system", system=True),
    RequiredSpell("wairu/fly/system", dict(TOKEN_VARS), system=True),
    RequiredSpell(
        "wairu/fly/iteration",
        {
            "goal": "Sample goal",
            "iteration": "1",
            "max_iterations": "10",
            "augmentation_section": "",
            "plan_block": "",
        },
    ),
    RequiredSpell("wairu/fly/continuation_tool_results", dict(TOKEN_VARS)),
    RequiredSpell("wairu/fly/retry_tools_approved", {
        "approved_tools": '[{"name":"run_command","arguments":{"command":"pwd"}}]',
    }),
    RequiredSpell("wairu/turn/continuation_direct_answer"),
    RequiredSpell("wairu/subagents/worker_system", dict(TOKEN_VARS), system=True),
    RequiredSpell("wairu/subagents/nested_worker_system", dict(TOKEN_VARS), system=True),
    RequiredSpell("wairu/subagents/post_edit_evidence"),
    RequiredSpell("wairu/subagents/continuation", dict(TOKEN_VARS)),
    RequiredSpell("wairu/subagents/continue_after_tool_limit", {
        "continuation": "Continue the unfinished review.", "assignment": "Review the schema.",
    }),
    RequiredSpell("wairu/subagents/peer_assignment", {
        "member": "1", "generation": "1", "positions": "2", "assignment": "Review the schema."
    }),
    RequiredSpell("wairu/subagents/guarded_peer_assignment", {
        "member": "1", "positions": "2", "assignment": "Review the schema.",
    }),
    RequiredSpell("wairu/subagents/peer_observation", {"envelope": '{"member":2,"observation":"File checked"}'}),
    RequiredSpell("wairu/subagents/cross_peer_assignment", {"worker": "reviewer", "assignment": "Review"}),
    RequiredSpell(
        "wairu/solvers/premature_complete",
        {**TOKEN_VARS, "progress_pct": "10", "next_step_block": ""},
    ),
    RequiredSpell("wairu/solvers/plan_exhausted", dict(TOKEN_VARS)),
    RequiredSpell("research/goal", {"topic": "Sample topic"}),
)


class GrimoireRuntime:
    """Owns the shared layered Grimoire instance and wairu's spell renders.

    Built once per surface by :func:`build_grimoire_runtime`; the underlying
    facade is handed to ``LLMCore.create(grimoire_instance=...)`` so llmcore
    and wairu read one composed control plane.

    Args:
        grimoire: The composed ``grimoire.Grimoire`` facade (layered).
        prompt_map: Optional wairu spell-id overrides from
            ``[wairu.grimoire] prompt_map`` (``spell_id -> replacement id``).
        user_layer: Name of the configured user overlay layer, or ``None``
            when only the bundled packs are loaded.
    """

    def __init__(
        self,
        grimoire: Any,
        *,
        prompt_map: Optional[Mapping[str, str]] = None,
        user_layer: Optional[str] = None,
    ) -> None:
        self._grimoire = grimoire
        self._prompt_map: dict[str, str] = {
            str(key): str(value) for key, value in (prompt_map or {}).items()
        }
        self._user_layer = user_layer
        # W3 (RuneCatalog): hooks replayed after reload() rebuilds the layers
        # — runtime-registered runes live only in memory and are dropped by a
        # reload, so the catalog re-registers its source of record here.
        self._reload_hooks: list[Callable[["GrimoireRuntime"], None]] = []
        self._reload_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def grimoire(self) -> Any:
        """The shared ``grimoire.Grimoire`` facade (pass to llmcore)."""
        return self._grimoire

    @property
    def user_layer(self) -> Optional[str]:
        """Name of the configured user overlay layer (``None`` = bundled only)."""
        return self._user_layer

    def skilldocs(self) -> list[tuple[SkillDoc, str]]:
        """Read knowledge and its provenance from one composed repository view."""
        repo = self._grimoire.repo
        resolve_layer = getattr(repo, "resolve_layer", None)
        return [
            (document, resolve_layer(document.id, "skilldoc") if resolve_layer else repo.manifest.name)
            for document in repo.list_skilldocs()
        ]

    def llmcore_options(self) -> dict[str, Any]:
        """Carry the host's review-role dependency check into llmcore startup."""
        options = {"grimoire_instance": self.grimoire}
        if self.user_layer is not None:
            from llmcore.api import LLMCore

            if "defer_grimoire_rune_requirement" in inspect.signature(LLMCore.create).parameters:
                options["defer_grimoire_rune_requirement"] = self.defers_rune_requirement
        return options

    def resolve_spell_id(self, spell_id: str) -> str:
        """Apply the ``[wairu.grimoire] prompt_map`` override for ``spell_id``."""
        return self._prompt_map.get(spell_id, spell_id)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, spell_id: str, **variables: Any) -> str:
        """Render a spell to a single string (strict conjure).

        Block contents are joined with ``"\\n\\n"`` — for the single-role
        spells wairu ships this IS the whole body.  Missing required
        variables raise (facade-level strictness, default on).

        Args:
            spell_id: The wairu spell id (``prompt_map`` overrides apply).
            **variables: Conjure variables (e.g. the signal tokens).

        Returns:
            The rendered prompt text.
        """
        resolved = self.resolve_spell_id(spell_id)
        conjured = self._grimoire.conjure_spell(resolved, variables=dict(variables))
        return "\n\n".join(block.content for block in conjured.blocks)

    def render_system(self, spell_id: str, **variables: Any) -> str:
        """Render a SYSTEM-only spell (system-prompt base text).

        Identical to :meth:`render` but additionally asserts every block of
        the resolved spell carries the SYSTEM role — a user override that
        smuggles USER/ASSISTANT blocks into a system-prompt spell would
        silently corrupt the message structure otherwise.

        Raises:
            ConfigurationError: When the resolved spell has non-SYSTEM blocks.
        """
        resolved = self.resolve_spell_id(spell_id)
        conjured = self._grimoire.conjure_spell(resolved, variables=dict(variables))
        return self._system_text(resolved, conjured)

    def capture_spell(self, spell_id: str, *, system: bool = False, **variables: Any) -> dict[str, Any]:
        """Return one rendered spell and its source revision from the same render."""
        resolved = self.resolve_spell_id(spell_id)
        conjured = self._grimoire.conjure_spell(resolved, variables=dict(variables))
        text = self._system_text(resolved, conjured) if system else "\n\n".join(block.content for block in conjured.blocks)
        provenance = conjured.provenance
        return {"spell": resolved, "layer": self._layer_hint(resolved),
                "source_revision": provenance.spell_hash if provenance is not None else None, "text": text}

    def _system_text(self, resolved: str, conjured: Any) -> str:
        bad_roles = sorted(
            {
                str(getattr(block.role, "value", block.role))
                for block in conjured.blocks
                if str(getattr(block.role, "value", block.role)).upper() != "SYSTEM"
            }
        )
        if bad_roles:
            raise ConfigurationError(
                f"Spell {resolved!r} (from layer "
                f"{self._layer_hint(resolved)!r}) must contain only SYSTEM "
                f"blocks to be used as a system prompt; found role(s): "
                f"{', '.join(bad_roles)}",
                config_key="wairu.grimoire",
            )
        return "\n\n".join(block.content for block in conjured.blocks)

    # ------------------------------------------------------------------
    # Validation & reload
    # ------------------------------------------------------------------

    def validate_startup(self) -> None:
        """Fail-loud validation of the composed control plane (wairu side).

        1. The user overlay layer (when configured) is structurally
           validated in isolation.
        2. EVERY id in :data:`REQUIRED_SPELLS` is rendered once with
           representative variables against the composed view.

        Any failure raises :class:`ConfigurationError` naming the spell and
        the winning layer.  The bundled packs are trusted here (their
        completeness is a pytest gate); llmcore separately validates its own
        required templates at ``LLMCore.create`` time against the same
        instance.
        """
        from grimoire.exceptions import ArtifactNotFoundError, IncludeError, MissingVariableError

        if self._user_layer is not None:
            self._validate_layer(self._user_layer)

        for required in REQUIRED_SPELLS:
            resolved = self.resolve_spell_id(required.spell_id)
            try:
                render = self.render_system if required.system else self.render
                render(required.spell_id, **required.sample_vars)
            except Exception as exc:
                layer = self._layer_hint(resolved)
                if isinstance(exc, MissingVariableError):
                    repair = "Check required variables and their defaults."
                elif isinstance(exc, (ArtifactNotFoundError, IncludeError)):
                    repair = "Check the configured spell mapping and the spell's includes."
                elif required.system and isinstance(exc, ConfigurationError):
                    repair = "Use only SYSTEM message blocks in this spell."
                else:
                    repair = "Check the overriding spell and its prompt_map entry."
                raise GrimoireStartupError(
                    f"Grimoire could not render required spell {required.spell_id!r} from layer {layer!r}. {repair}",
                    reason="required_spell_invalid", layer=layer, spell_id=required.spell_id,
                ) from None

    def _validate_layer(self, layer_name: str) -> None:
        """Structurally validate one overlay layer; errors are fatal."""
        try:
            result = self._grimoire.validate(layer=layer_name)
        except Exception:
            raise GrimoireStartupError(
                f"Grimoire layer {layer_name!r} could not be validated. Check the overlay with `grimoire doctor`.",
                reason="layer_validation_failed", layer=layer_name,
            ) from None
        errors = [
            diagnostic
            for diagnostic in getattr(result, "diagnostics", [])
            if str(getattr(diagnostic, "severity", "")).lower().endswith("error")
        ]
        errors = [error for error in errors if not self.defers_rune_requirement(layer_name, error)]
        if errors:
            location = {}
            for key in ("artifact_id", "field"):
                value = getattr(errors[0], key, None)
                if (isinstance(value, str) and 0 < len(value) <= 256
                        and all(char.isalnum() or char in "._-/" for char in value)
                        and redact_known_secrets(value) == value):
                    location[key] = value
            affected = []
            if artifact := location.get("artifact_id"):
                affected.append(f"artifact {artifact!r}")
            if field_name := location.get("field"):
                affected.append(f"field {field_name!r}")
            finding = f"First finding concerns {' and '.join(affected)}. " if affected else ""
            raise GrimoireStartupError(
                f"Grimoire layer {layer_name!r} has {len(errors)} validation error(s). "
                f"{finding}Check the overlay with `grimoire doctor`.",
                reason="layer_validation_failed", layer=layer_name, **location,
            )

    def defers_rune_requirement(self, layer_name: str, diagnostic) -> bool:
        """Resolve review dependencies against the scoped worker tools at admission."""
        from wairu.sessions.swarm_roles import WORKER_ROLE_OUTPUTS

        if layer_name != self.user_layer or getattr(diagnostic, "field", None) != "requires_runes":
            return False
        spell = diagnostic.artifact_id
        if self._layer_hint(spell) != layer_name:
            return False
        role = self._grimoire.get_spell(spell).attributes.get("grimoire_role")
        return isinstance(role, dict) and role.get("schema") == "grimoire.role.v1" and role.get("output") in WORKER_ROLE_OUTPUTS

    def add_reload_hook(self, hook: Callable[["GrimoireRuntime"], None]) -> None:
        """Register a callback replayed after every :meth:`reload`.

        The W3 :class:`~wairu.plugins.rune_catalog.RuneCatalog` uses this to
        re-register its runtime runes — a layer reload rebuilds the composed
        view from disk, dropping anything registered only in memory.
        """
        self._reload_hooks.append(hook)

    def reload(self) -> None:
        """Reload every layer from disk, then replay runtime registrations.

        Serialized under a lock so a reload cannot interleave with another
        reload's replay phase (risk register #5).
        """
        with self._reload_lock:
            self._grimoire.reload()
            for hook in list(self._reload_hooks):
                try:
                    hook(self)
                except Exception as exc:
                    logger.warning("Grimoire reload replay hook failed: %s", exc)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _layer_hint(self, spell_id: str) -> str:
        """Best-effort 'which layer wins' hint for error messages."""
        try:
            return str(self._grimoire.resolve_layer(spell_id, "spell"))
        except Exception:
            return "unknown"


def build_grimoire_runtime(
    section: Any,
    *,
    validate: bool = True,
    overlay_writable: bool = True,
) -> GrimoireRuntime:
    """Compose the shared layered Grimoire runtime from ``[wairu.grimoire]``.

    Layer order: ``llmcore-builtin`` < ``wairu-core`` < optional ``user``
    overlay (writable; scaffolded when the directory does not exist yet).

    Config keys honored:

    * ``user_repo_path`` — optional user overlay repo (``repo_path`` is the
      deprecated alias).  An unloadable overlay is a hard startup error.
    * ``strict`` — conjure strictness (default ``True``; missing required
      variables raise).
    * ``prompt_map`` — wairu spell-id overrides (``spell_id -> spell_id``).
    * ``enabled`` — DEPRECATED and ignored (warned): grimoire is wairu's
      control plane; the bundled packs always load.

    Args:
        section: The ``[wairu.grimoire]`` config mapping (anything non-dict
            is treated as ``{}``).
        validate: Run :meth:`GrimoireRuntime.validate_startup` before
            returning (default; tests may skip it).
        overlay_writable: Allow creating and writing the user layer. Read-only
            inspectors set this to False.

    Returns:
        A ready :class:`GrimoireRuntime`.

    Raises:
        ConfigurationError: Fail-loud — the layers could not be composed or
            a required spell does not render.
        ImportError: ``grimoire`` or ``llmcore`` is not installed (broken
            environment; both are hard wairu dependencies).
    """
    cfg: Mapping[str, Any] = section if isinstance(section, Mapping) else {}

    if "enabled" in cfg:
        logger.warning(
            "[wairu.grimoire] 'enabled' is deprecated and IGNORED — grimoire "
            "is wairu's prompt/tool control plane and the bundled packs "
            "always load. Remove the key from your config."
        )

    user_repo_path = str(cfg.get("user_repo_path") or "").strip()
    legacy_repo_path = str(cfg.get("repo_path") or "").strip()
    if legacy_repo_path and not user_repo_path:
        logger.warning(
            "[wairu.grimoire] 'repo_path' is deprecated — rename it to "
            "'user_repo_path' (honoring it as the user overlay for now)."
        )
        user_repo_path = legacy_repo_path

    strict = bool(cfg.get("strict", True))
    prompt_map = cfg.get("prompt_map")
    if not isinstance(prompt_map, Mapping):
        prompt_map = {}

    from grimoire import Grimoire, exceptions as grimoire_errors
    from llmcore.grimoire_runtime import bundled_pack_path

    from wairu.config import get_bundled_prompts_path

    roots: list[tuple[str, Any, bool]] = [
        (LLMCORE_LAYER, bundled_pack_path(), False),
        (WAIRU_LAYER, get_bundled_prompts_path(), False),
    ]
    if user_repo_path:
        roots.append((USER_LAYER, Path(user_repo_path).expanduser(), overlay_writable))

    try:
        grimoire = Grimoire.layered(roots, strict=strict, load_strict=True)
    except Exception as exc:
        if isinstance(exc, getattr(grimoire_errors, "RepoLoadError", ())):
            location = {}
            if exc.artifact_path is not None:
                location["artifact_path"] = exc.artifact_path
            if exc.artifact_kind is not None:
                location["artifact_kind"] = exc.artifact_kind
            raise GrimoireStartupError(str(exc), reason=exc.reason, layer=exc.layer, **location) from None
        raise GrimoireStartupError(
            "Grimoire control plane could not load. Check the configured user overlay and bundled packs.",
            reason="layer_load_failed",
        ) from None

    runtime = GrimoireRuntime(
        grimoire,
        prompt_map=prompt_map,
        user_layer=USER_LAYER if user_repo_path else None,
    )
    if validate:
        runtime.validate_startup()
    logger.info(
        "Grimoire control plane ready: layers=%s",
        grimoire.layers or [WAIRU_LAYER],
    )
    return runtime


_bundled_runtime: Optional[GrimoireRuntime] = None
_bundled_runtime_lock = threading.Lock()


def bundled_runtime() -> GrimoireRuntime:
    """Process-wide bundled-only runtime (no user overlay), built lazily.

    Fallback for call sites that have no session-configured runtime handy —
    module-level defaults (the dispatcher's tool-results continuation),
    directly-constructed components in tests, and depth-1 subagent workers.
    Session surfaces always prefer their own runtime (which may include the
    user overlay); this one composes exactly the two bundled packs, whose
    completeness is a pytest gate, so it never needs startup validation.

    Unlike :func:`build_grimoire_runtime` (strict — a session must compose
    the full control plane), this helper degrades to a wairu-core-only view
    when llmcore's pack cannot be located (unit tests stub ``llmcore`` in
    ``sys.modules``): every wairu-required spell lives in the wairu pack,
    so wairu renders are unaffected.
    """
    global _bundled_runtime
    if _bundled_runtime is None:
        with _bundled_runtime_lock:
            if _bundled_runtime is None:
                try:
                    _bundled_runtime = build_grimoire_runtime({}, validate=False)
                except ImportError as exc:
                    logger.warning(
                        "llmcore bundled pack unavailable (%s) — composing the "
                        "fallback runtime from the wairu-core pack only",
                        exc,
                    )
                    from grimoire import Grimoire

                    from wairu.config import get_bundled_prompts_path

                    grimoire = Grimoire.layered(
                        [(WAIRU_LAYER, get_bundled_prompts_path(), False)],
                        strict=True,
                        load_strict=True,
                    )
                    _bundled_runtime = GrimoireRuntime(grimoire)
    return _bundled_runtime
