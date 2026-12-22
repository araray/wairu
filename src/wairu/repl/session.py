# src/wairu/repl/session.py
"""
Wairu REPL Session Manager

The REPLSession class manages an interactive conversation session with
the Darwin cognitive cycle. It handles:
- Session lifecycle (create, resume, save)
- User input processing
- Command handling (/help, /goal, etc.)
- Agent interaction via CognitiveCycle
- Output rendering

This is the core of Wairu's interactive mode.
"""

import asyncio
import json
import logging
import os
import re
import shlex
import signal
import sqlite3
import sys
import threading
import uuid
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.markup import escape

from wairu.credentials import SessionProviderKeys
from wairu.exceptions import SessionError
from wairu.plugins.line_reader import compact_numbered_feedback_from_config
from wairu.project_context import ProjectContextSnapshot, capture_project_context
from wairu.repl.command_input import DRAFT_PARK_PREFIX, OperatorHistory, SlashCompleter, is_credential_command
from wairu.repl.commands import REPLCommandHandler
from wairu.repl.provider_attempt import LastProviderAttempt, ProviderAttempt, provider_failure
from wairu.sessions.stream_idle import stream_idle_seconds_from_config

# W1: token detectors come from the single source of truth in
# wairu.sessions.signals (the same constants the wairu-core spells receive
# as conjure variables), so prompts and parsers cannot drift.
from wairu.sessions import signals as _signals
from wairu.sessions.batch_patch import revisioned_line_patches_from_config
from wairu.sessions.coding_archive import storage_binding, verify_archive_binding
from wairu.sessions.coding_pool import CodingPool, bind_coding_pool, prepare_coding_pool
from wairu.sessions.followups import Followup, StaleFollowup
from wairu.sessions.coding_receipts import (
    GRIMOIRE_SKILLDOC_PROFILE,
    RECORDED_PROJECT_BINDINGS,
    RECORDED_SQLITE_CONNECTION_BINDING,
    WORKSPACE_EDIT_PERMISSION,
    CodingReceipts,
    DialogueAdvanced,
    SavedAnswerNeedsReview,
    UnsettledTurn,
    archived_binding,
    pending_interactive,
    saved_history,
    valid_llmcore_bootstrap,
    verify_settled_history,
)
from wairu.sessions.correlation import correlation_scope
from wairu.sessions.deferred_tools import (
    compact_tool_annotations_from_config, eager_tools_from_config, exact_tool_search_from_config,
    tool_schema_budget_from_config,
)
from wairu.sessions.saved_text_reads import offload_file_feedback_from_config, saved_text_requires_selector_from_config
from wairu.sessions.journal import JournalConflict, JournalWriter, _is_contention, contract_digest, default_journal
from wairu.sessions.reference_dirs import read_reference_dirs, with_reference_dirs
from wairu.sessions.required_check import (
    AUTOMATIC_CHECK_RESERVATION_KEY,
    EXIT_REQUIRED_CHECK_FAILED,
    RESERVED_CHECK_FIELDS,
    RequiredCheckOverride,
    RequiredCheckSelection,
    local_verifier_fallback_fields,
    pinned_verifier_arguments,
    read_workspace_check_selection,
    required_check_completion,
    required_check_failed,
    required_check_summary,
    reserve_final_check_after_edits,
    verifier_edit_observation_fields,
    verifier_supervision_fields,
    reserved_check_fields,
    valid_check_command,
    valid_check_tail_lines,
    verifier_prompt_command,
    write_workspace_check,
)
from wairu.sessions.response_schema import ResponseSchema, response_failure_text
from wairu.sessions.session_plans import format_plan, plan_command, plan_document, plan_pin, planning_instruction, read_plan
from wairu.sessions.spending import (
    BUDGET_ADMISSION_BUSY, BudgetLedger, bind_coding_spend, guarded_turn_schedule, require_guarded_chat,
)
from wairu.sessions.swarm_scheduling import recorded_capacity_schedule
from wairu.sessions.tool_dispatch import (
    ToolDispatcher,
    coding_loop_from_config,
    keep_coding_journal_open_from_config,
    recorded_response_token_reserve,
    stream_text_from_config,
    tool_role_mode_from_config,
)
from wairu.sessions.tool_outcomes import (
    DEFAULT_TOOL_ROUNDS, TOOL_LIMIT_SYNTHESIS_POLICY, foreground_argument_repair_options, max_output_tokens_from_config, max_tool_rounds_from_config,
    offload_shell_feedback_from_config, output_limit_redraft_from_config, reasoning_tokens_from_config,
    recorded_reply_notices, tool_limit_notice, tool_outcome_status,
)
from wairu.sessions.usage import UsageTally
from wairu.sessions.required_edits import (
    LAST_EDIT_GROUP_LIMIT,
    LAST_EDIT_GROUP_REQUEST_LOCAL,
    LAST_EDIT_GROUP_RETRY,
    LAST_EDIT_REFRESH_BYTES,
    LAST_EDIT_SOURCE_BYTES,
    LAST_EDIT_WHOLE_FILE_READS,
    REQUIRED_EDIT_CHECK_GUIDANCE_VERSION,
    REQUIRED_EDIT_VERSION,
    last_edit_recovery_fields,
    read_edit_recovery_fields,
    required_edit_completion,
    revisioned_file_read_fields,
)
from wairu.spec_verification import observe_spec_completion, spec_completion_failed
from wairu.tui.components import (
    StreamRenderer,
    create_diff_panel,
    create_todo_panel,
    display_assistant_message,
    display_error,
    display_system_message,
    format_darwin_stream_line,
    format_tool_activity_line,
)

if TYPE_CHECKING:
    from wairu.config.resolver import EffectiveConfig
    from wairu.plugins.swarm import TerminalSwarmGrant
    from wairu.repl.route_picker import RouteChoice
    from wairu.repl.startup_route import StartupRoute
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.mutation_preview import MutationPreview
    from wairu.sessions.session_history import SessionSelection
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.trace_catalog import RecordedTrace

logger = logging.getLogger(__name__)
console = Console()


@dataclass(frozen=True)
class FreshConversation:
    """Interactive settings to carry across a local conversation reopen."""

    provider: str | None
    model: str | None
    engine: str
    persona: str | None
    router_enabled: bool | None
    manual_route: bool
    effort: str | None
    listed_effort_required: bool
    worker_route: "StartupRoute | None"
    record_turns: bool
    budget: str | None
    pool: str | None
    previous_session: str
    pending_turn: str | None
    target_session: str | None = None
    reloading: bool = False
    tool_round_limit: int | None = None
    required_check_override: RequiredCheckOverride = field(default=None, repr=False)
    tool_schema_budget_override: int | None = None


class _UnavailableReply(str):
    """Displayable failure text for a turn that produced no model reply."""


def _includes_recorded_dialogue(submission) -> bool:
    """Owner prompts and goal rounds share the conversation's settled dialogue."""
    from wairu.sessions.conversation_goals import GoalRound

    return (submission is None or isinstance(submission, (Followup, GoalRound))
            or getattr(submission, "include_darwin", False))


# Display cleanup for model output shown in the REPL.  Reasoning models
# (e.g. qwen3) emit <think>…</think> blocks, and the tool-results feedback
# turn instructs the agent to emit control tokens (GOAL_COMPLETE /
# NEEDS_ESCALATION) that the model then echoes.  None of that is the answer —
# strip it from what the user sees (the dispatcher keeps the raw text for
# fly's completion detection).
_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think(?:ing)?>", re.IGNORECASE)
_GOAL_COMPLETE_RE = _signals.token_regex(_signals.GOAL_COMPLETE)
_NEEDS_MARKER_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{_signals.NEEDS_ESCALATION}|{_signals.NEEDS_CLARIFICATION})\s*:?\s*",
    re.IGNORECASE,
)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def _as_bool(value: Any, *, default: bool) -> bool:
    """Coerce a config value (bool / "true"/"false" / 1/0) to bool."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def clean_assistant_text(text: Optional[str]) -> str:
    """Strip reasoning blocks and control tokens from a displayed reply.

    Removes ``<think>…</think>`` reasoning, stray think tags, the
    ``GOAL_COMPLETE`` completion token, and ``NEEDS_ESCALATION`` /
    ``NEEDS_CLARIFICATION`` markers (keeping any trailing question text), then
    collapses the blank lines left behind.  When cleaning empties the text
    (the model returned ONLY reasoning and/or a bare completion token, with no
    real answer) it returns a plain notice — never the raw ``<think>`` internals
    or a lone ``GOAL_COMPLETE``.
    """
    if not text:
        return text or ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_TAG_RE.sub("", cleaned)
    cleaned = _GOAL_COMPLETE_RE.sub("", cleaned)
    cleaned = _NEEDS_MARKER_RE.sub("", cleaned)
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned).strip()
    if cleaned:
        return cleaned
    return (
        "(The model finished without giving an answer — it returned only "
        "internal reasoning or a completion signal. Try rephrasing the request.)"
    )


#: The runtime engine choices exposed by ``--engine`` / ``/engine`` (task).
#:
#: * ``lite``   — every turn uses the default ToolDispatcher path (Darwin OFF).
#: * ``darwin`` — every turn is forced through the F4 streaming Darwin engine.
#: * ``auto``   — the F5 router decides per turn (COMPLEX → darwin, else lite);
#:   the historical ``[wairu.darwin] repl_routing`` behaviour, now switchable.
VALID_ENGINES: tuple[str, ...] = ("lite", "darwin", "auto")


def normalize_engine(value: Optional[str]) -> Optional[str]:
    """Return a validated lower-cased engine name, or ``None`` when invalid/empty.

    Used by both the ``--engine`` CLI flag and the ``/engine`` command so the
    two share one parse/validation rule.
    """
    if value is None:
        return None
    candidate = value.strip().lower()
    return candidate if candidate in VALID_ENGINES else None


class REPLSession:
    """
    REPL Session Manager.

    Manages an interactive session with the Darwin cognitive cycle.
    Handles session persistence, command processing, and agent interaction.

    Args:
        config_path: Path to configuration file
        provider: LLM provider override
        model: Model override
        session_id: Existing session ID to resume
        enable_tui: Enable rich TUI features
        explicit_model: True when the user explicitly pinned a provider/model
            on the CLI — the F5 smart router then never routes (the /model
            auto command can still opt back in at runtime).
        router_enabled: F5 router enabled-state override: ``True`` when the
            user passed ``--model auto``; ``None`` (default) defers to the
            ``[wairu.router] enabled`` config key.
        engine: Runtime engine to START in — ``lite`` (default), ``darwin``,
            or ``auto``.  ``None`` defers to the config default (``auto`` when
            ``[wairu.darwin] repl_routing`` is on, else ``lite``); an invalid
            value is ignored (deferred to the config default).  Switchable at
            runtime with the ``/engine`` command.
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        enable_tui: bool = True,
        explicit_model: bool = False,
        router_enabled: Optional[bool] = None,
        persona: Optional[str] = None,
        engine: Optional[str] = None,
        record_turns: bool = False,
        resume_turn: CodingReceipts | None = None,
        resume_darwin_turn: "DarwinRecording | None" = None,
        budget: str | None = None,
        pool: str | None = None,
        trace_dir: Path | None = None,
        trace_context: bool = False,
        trace_workers: bool = False,
        trace_http: bool = False,
        trace_http_bodies: int | None = None,
        trace_worker_http_bodies: int | None = None,
        startup_route: Optional["StartupRoute"] = None,
        provider_keys: SessionProviderKeys | None = None,
        launch_key_provider: str | None = None,
        restore_session_route: bool = False,
        launch_effort: str | None = None,
        launch_provider_default: bool = False,
        startup_route_is_explicit: bool = False,
        response_schema: ResponseSchema | None = None,
        scoped_instructions_default: bool = False,
        batch_reads_default: bool = False,
        tool_round_limit: int | None = None,
        required_check: RequiredCheckOverride = None,
        required_edit_paths: list[str] | None = None,
        route_sources: dict[str, str] | None = None,
        tool_schema_budget_override: int | None = None,
        resume_swarm_grant: "TerminalSwarmGrant | None" = None,
        next_profile: bool = False,
    ):
        from wairu.repl.recovery import TurnRecovery

        self.config_path = config_path
        self.turn_recovery = TurnRecovery(self)
        self.response_schema = response_schema
        self._required_check_override = required_check
        self._required_edit_paths = required_edit_paths
        if isinstance(required_check, str):
            required_check = RequiredCheckSelection(required_check) if required_check else False
        self._required_check_selection = required_check or None
        self._tool_round_limit = (
            max_tool_rounds_from_config({"max_tool_rounds": tool_round_limit}) if tool_round_limit is not None else None
        )
        self._tool_schema_budget_override = tool_schema_budget_override
        self._owns_provider_keys = provider_keys is None
        self._session_provider_keys = provider_keys if provider_keys is not None else SessionProviderKeys()
        self._launch_key_provider = launch_key_provider
        self.provider = provider
        self.model = model
        self.route_sources = dict(route_sources or ())
        self._provider_attempts = LastProviderAttempt()
        self._classic_turn_stop = None
        opening = resume_turn.opened if resume_turn is not None else {}
        same_route = (provider in (None, opening.get("provider")) and model in (None, opening.get("model")))
        saved_route = (opening.get("options") or {}) if same_route else {}
        self.manual_route = saved_route.get("manual_route") is True
        self.reasoning_effort: str | None = saved_route.get("effort")
        if same_route and (budget_route := getattr(resume_turn, "managed_budget_route", None)):
            if (budget_effort := budget_route.openrouter_quote.get("reasoning_effort")) is not None:
                self.manual_route = True
                self.reasoning_effort = budget_effort
        if self.reasoning_effort is not None:
            self.route_sources["effort"] = "recorded turn"
        self.listed_effort_required = saved_route.get("listed_effort") is True
        self._startup_route = startup_route
        self._startup_route_is_explicit = startup_route_is_explicit
        self._unavailable_saved_route: StartupRoute | None = None
        self._unavailable_launch_route: tuple[str, str | None, str | None] | None = None
        self._launch_effort = launch_effort
        self._launch_provider_default = launch_provider_default
        self._restore_session_route = restore_session_route
        self.startup_route_notice = ""
        self.startup_credential_missing = False
        self.startup_provider_dependency = None
        # F5 smart router: built in initialize() from [wairu.router] +
        # [wairu.model_tiers]; None until then (or on any build failure).
        self._router: Optional[Any] = None
        self._explicit_model = explicit_model
        self._router_enabled_override = router_enabled
        # F7: persona requested on the CLI (--persona); falls back to
        # [wairu.persona] default when None.  Resolved + applied in
        # initialize(); switchable at runtime via /persona.
        self._persona_cli = persona
        self._active_persona: Optional[Any] = None
        # True when an active persona's prompt overlay still needs to reach
        # the model (set on apply; consumed on the next turn — via the system
        # prompt on the first turn, else ridden on the user message).
        self._persona_overlay_pending = False
        self._requested_session = session_id is not None
        self.session_id = session_id or str(uuid.uuid4())[:8]
        # llmcore chat session id — the source of truth for transcripts
        # (PR-2).  Defaults to the wairu session id; on resume it is
        # re-attached from the persisted value so both runs append to the
        # SAME llmcore session instead of forking a parallel one.
        self.llmcore_session_id: str = self.session_id
        self._lite_recording = record_turns or resume_turn is not None or resume_darwin_turn is not None
        self._turn_engine: ContextVar[str | None] = ContextVar("wairu_turn_engine", default=None)
        self.next_profile = next_profile
        self._scoped_instructions_default = scoped_instructions_default
        self._batch_reads_default = batch_reads_default
        self._workspace_edit_scope: tuple[str, str] | None = None
        self._reference_dirs: tuple[str, ...] = ()
        self._resume_coding_turn = resume_turn
        self._resume_darwin_turn = resume_darwin_turn
        self._resume_swarm_grant = resume_swarm_grant
        self._recorded_budget = resume_turn.budget_id if resume_turn is not None else budget
        self.recorded_pool_name = resume_turn.pool_name if resume_turn is not None else pool
        self._recorded_pool = resume_turn.pool if resume_turn is not None else None
        self._trace_dir = trace_dir
        self._trace_context = trace_context
        self._trace_workers = trace_workers or trace_worker_http_bodies is not None
        self._trace_http = trace_http
        self._trace_http_bodies = trace_http_bodies
        self._trace_worker_http_bodies = trace_worker_http_bodies
        self._trace_capture_override = None
        self._tracked_context = None
        self.latest_darwin_trace: RecordedTrace | None = None
        self.enable_tui = enable_tui

        # Components initialized in initialize()
        self._llmcore: Optional[Any] = None  # LLMCore instance (handles confy config)
        self._model_catalogs = {}
        self._catalog_cache_profile = None
        self._completion_providers = {}
        self._completion_catalog_scopes = {}
        self._config: Optional[Any] = None
        self._config_snapshot: EffectiveConfig | None = None
        self._agent_state: Optional[Any] = None
        self._goal_manager: Optional[Any] = None
        self._command_handler: Optional[REPLCommandHandler] = None
        self._prompt_session: Optional[PromptSession] = None
        self._plugin_registry: Optional[Any] = None
        self._tool_dispatcher: Optional[ToolDispatcher] = None
        self._side_usage = UsageTally()
        self._swarm = None
        self._recovering_swarm = None
        self.worker_route: str | None = None
        self._worker_route_preference: StartupRoute | None = None
        self._goal_driver = None
        self._title_task: asyncio.Task | None = None
        self.conversation_goal_armed = None
        self._next_prompt_draft: str | None = None
        self._processing_input = False
        self._config_reload_lock = asyncio.Lock()
        # F1: MCP tool sources built from [wairu.mcp.servers.*]; connected
        # lazily on first dispatcher turn and closed in cleanup().
        self._mcp_sources: list[Any] = []
        self._mcp_server_configs: list[Any] | None = None
        # F8: Grimoire rune tool sources ([wairu.grimoire.skills]); loaded
        # lazily on first dispatcher turn and closed in cleanup(). Also the
        # optional Grimoire facade + procedural selector for /skills and the
        # one-line skill suggestion hint (all default OFF).
        self._grimoire_sources: list[Any] = []
        self._grimoire: Optional[Any] = None
        self._grimoire_procedural_selector: Optional[Any] = None
        # W0: shared Grimoire control-plane runtime (llmcore-builtin <
        # wairu-core < user); built fail-loud in _load_config and handed to
        # LLMCore.create.  Owns the REPL's spell renders.
        self._grimoire_runtime: Optional[Any] = None
        # W3: session RuneCatalog (single tool path) — plugin tools register
        # once as runes; both engines read its policy.
        self._rune_catalog: Optional[Any] = None
        # F2: live renderer for the turn currently streaming (if any); the
        # dispatcher's on_token/on_tool_activity callbacks route to it.
        self._stream_renderer: Optional[StreamRenderer] = None
        # F2 "Full": optional full-screen (Textual) TUI bridge.  Default
        # ``None`` keeps the terminal REPL byte-for-byte unchanged.  When the
        # Textual app installs a bridge via :meth:`attach_ui`, the streaming
        # token / tool-activity / approval / final-message / usage / todo /
        # darwin-line paths route into its widgets instead of the rich console
        # and the transient ``StreamRenderer`` is suppressed.
        self._ui: Optional[Any] = None
        # F3: project context (WAIRU.md) block, computed once at session
        # start and appended to every system prompt.
        self._project_context_block: str = ""
        self._last_memory_recall: dict | None = None
        self._project_snapshot = ProjectContextSnapshot()
        # F3: pre-image snapshot store backing /undo (set with the
        # dispatcher; None when tool calling is unavailable).
        self._undo_manager: Optional[Any] = None
        # F3: [wairu.hooks] runner (None = hooks disabled, the default).
        self._hook_runner: Optional[Any] = None
        self._session_start_hook_fired = False
        # F12: [wairu.budget] warn-once watcher (None = off, the default).
        self._budget_watcher: Optional[Any] = None
        # SF-1: [wairu.moderation] guard (None = disabled, the default).
        self._moderation_guard: Optional[Any] = None
        # F4: lazy Darwin manager for COMPLEX-turn routing ([wairu.darwin]
        # repl_routing=false default — the manager is only built when the
        # gate is on AND a complex turn arrives).
        self._darwin_manager: Optional[Any] = None
        self._darwin_unavailable = False
        # Runtime engine toggle (task): explicit runtime override of the
        # per-turn engine.  ``None`` = defer to the config default (see
        # ``active_engine``); a concrete value is set by ``--engine`` at
        # startup or the ``/engine`` command mid-session, and then wins over
        # config.  An invalid ``--engine`` value normalises to ``None``.
        self._engine_override: Optional[str] = normalize_engine(engine)
        # F12: images staged by /image, attached to the NEXT turn's first
        # chat via the inline_images convention, then cleared. Empty = none.
        self._pending_attachments: list[dict[str, Any]] = []

        # Session state
        self._initialized = False
        self._running = False
        self.fresh_conversation: FreshConversation | None = None
        self._prepare_profile_reload = None
        self._staging_profile_reload = False
        self.session_selection: SessionSelection | None = None
        self._turn_count = 0
        self._turn_sequence = 0
        self._tokens_used = 0
        self._darwin_usage_tally = UsageTally()
        self._darwin_usage_turn: int | None = None
        self._darwin_attempts: list[dict] = []
        # S-3: correlation id of each turn this run (turn number → id);
        # read back by /cost for per-turn attribution.
        self._turn_correlation_ids: dict[int, str] = {}
        # F6: tool names used this run (for the episodic memory) and the
        # once-only guard for session-end capture.
        self._tools_used: set[str] = set()
        self._episode_captured = False
        self._started_at = datetime.now(timezone.utc).isoformat()
        # Conversation turns for this run; on resume, seeded from the
        # llmcore session so /history shows restored turns.
        self._transcript: list[dict[str, Any]] = []
        self._legacy_import: dict | None = None
        self._portable_import: dict | None = None

        # Data directory
        self._data_dir = Path.home() / ".local" / "share" / "wairu"
        self._session_dir = self._data_dir / "sessions"
        self._history_file = self._data_dir / "history"

    async def initialize(self) -> None:
        """
        Initialize the REPL session.

        Loads configuration, initializes llmcore components, and sets up
        plugins and the tool dispatcher. If a session_id was provided,
        attempts to restore that session.
        """
        if self._initialized:
            return

        logger.info(f"Initializing REPL session: {self.session_id}")

        # Ensure data directories exist
        self._session_dir.mkdir(parents=True, exist_ok=True)

        # Load configuration
        await self._load_config()
        if self._requested_session:
            from wairu.sessions.legacy_session import validate_legacy_session
            from wairu.sessions.portable import validate_portable_session
            from wairu.sessions.session_forks import validate_session_fork

            journal, workspace = default_journal(), str(Path.cwd().resolve())
            await validate_session_fork(journal, workspace, self.session_id, self._llmcore)
            self._legacy_import = await validate_legacy_session(self._llmcore, journal, workspace, self.session_id)
            self._portable_import = await validate_portable_session(self._llmcore, journal, workspace, self.session_id)

        # Runtime engine toggle (task): resolve the concrete startup engine now
        # that config is loaded.  ``--engine`` (if valid) already pinned the
        # override in __init__; otherwise fall back to the config default
        # (``[wairu.darwin] repl_routing`` → auto, else lite) so /engine and the
        # status line report a concrete value.  Runtime /engine still overrides.
        if self._engine_override is None:
            self._engine_override = self._config_default_engine()
        if self.active_engine == "auto" and self._recorded_budget is not None:
            raise SessionError("Select --engine lite or --engine darwin for a budgeted run.")
        if self._supports_interactive_verifier() and self._required_check_override is None:
            self._required_check_selection = await asyncio.to_thread(
                read_workspace_check_selection, default_journal(), str(Path.cwd().resolve()),
            )

        # F3: load the project context (WAIRU.md) once for this session.
        self._project_context_block = self._build_project_context_block()

        # F5: smart router (heuristic classification → model tier).
        self._router = self._build_router()

        # A recorded parent already owns its original start hook.
        if (
            self.has_turn_to_resume
            or await self._pending_recorded_turn()
            or await self._find_archive_binding(fallback=True)
            or plan_pin(await self._session_plan())
        ):
            self._session_start_hook_fired = True
        # F3: [wairu.hooks] — build the runner and fire session_start once.
        await self._init_hooks()

        # F12: [wairu.budget] warn thresholds (missing/zero → disabled).
        self._budget_watcher = self._build_budget_watcher()

        # Restore an existing session BEFORE wiring the dispatcher so it
        # attaches to the recorded llmcore session id (PR-2).
        has_saved_session = await self._session_exists(self.session_id)
        if has_saved_session:
            await self._restore_session()
        elif self._requested_session and not self.has_turn_to_resume:
            await self._rebuild_transcript_from_llmcore()
        if self._legacy_import:
            counts = self._legacy_import["legacy_counters"]
            self._turn_sequence = max(self._turn_sequence, counts.get("turn_sequence", 0), counts.get("turn_count", 0))
        if self._resume_coding_turn and not self._resume_coding_turn.archived:
            self.llmcore_session_id = self._resume_coding_turn.opened["llmcore_session_id"]

        # Initialize llmcore components
        await self._init_llmcore()
        await self._follow_archive_binding(
            fallback=not has_saved_session, validate=True,
        )
        if self._resume_coding_turn is None and self._record_coding_turns and self._requested_session:
            from wairu.repl.recovery import pending_terminal_answer

            self._resume_coding_turn = await pending_terminal_answer(self)
        if self._resume_coding_turn and not self._resume_coding_turn.archive_request:
            opening = self._resume_coding_turn.opened
            await self._restore_turn_prompt(
                opening, self._resume_coding_turn.id, limit=opening["history"]["count"],
            )
        elif self._resume_darwin_turn is not None:
            recording = self._resume_darwin_turn
            if recording.abandoned:
                await self._rebuild_transcript_from_llmcore()
            else:
                await self._restore_turn_prompt(recording.opening, recording.writer.id)

        # Initialize plugins + tool dispatcher (enables tool calling in REPL)
        await self._init_plugins_and_dispatcher()

        # Initialize command handler (builtin commands + plugin-contributed
        # commands via the WairuPlugin.get_commands() hook, F2).
        from wairu.repl.model_catalog import restore_catalogs

        await asyncio.to_thread(restore_catalogs, self)
        if self._requested_session:
            await self.restore_worker_route()
        self._command_handler = REPLCommandHandler(self)
        if self._plugin_registry is not None:
            try:
                added = await self._command_handler.register_plugin_commands(
                    self._plugin_registry
                )
                if added:
                    logger.info("Registered %d plugin REPL command(s)", added)
            except Exception as e:
                logger.warning(f"Plugin command registration skipped: {e}")

        # F7: resolve + apply the CLI --persona (or the [wairu.persona]
        # default). Off by default; a bad name warns and leaves no persona.
        self._apply_initial_persona()
        # Initialize prompt toolkit session
        editing = KeyBindings()

        @editing.add("escape", "z")
        def prepare_park(event):
            buffer = event.current_buffer
            if buffer.text.strip() and not buffer.text.lstrip().startswith(("/", "!")):
                buffer.cursor_position = 0
                buffer.insert_text(DRAFT_PARK_PREFIX)

        self._prompt_session = PromptSession(
            history=OperatorHistory(str(self._history_file)),
            auto_suggest=AutoSuggestFromHistory(),
            completer=SlashCompleter(self._command_handler.registry),
            key_bindings=editing,
        )

        self._initialized = True
        logger.info("REPL session initialized")

    async def run(self, *, draft: str = "") -> None:
        """
        Run the main REPL loop.

        Continuously prompts for user input and processes it until
        the user exits or an error occurs.
        """
        if not self._initialized:
            raise SessionError("Session not initialized", session_id=self.session_id)

        self._running = True

        console.print("\n[dim]Type /help for commands, or just chat![/dim]")
        # Subtle note when a non-default engine is active (task): lite is the
        # default and stays silent so the standard REPL banner is unchanged.
        if self.active_engine != "lite":
            console.print(
                f"[dim]Engine: {self.active_engine} — /engine to switch[/dim]"
            )
        console.print()
        if self.has_turn_to_resume:
            await self.resume_recorded_turn()
        if draft:
            console.print("[dim]Draft restored.[/dim]")

        attempted_followup = None
        attempted_local = None
        retained_draft = draft
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        while self._running:
            try:
                queue = self.recorded_followup_queue() if interactive else None
                if (queue is not None and not retained_draft and not self.staged_images
                        and not self.needs_model_selection and self.can_admit_local_followups):
                    try:
                        entries = await asyncio.to_thread(queue.entries)
                        if (entries and entries[0].state == "queued" and entries[0] != attempted_local
                                and not await self._pending_recorded_turn()):
                            attempted_local = entries[0]
                            if await self._run_classic_followup(queue, attempted_local):
                                continue
                    except (OSError, ValueError, sqlite3.Error):
                        display_error("Could not inspect the saved follow-up queue. Use /queue to retry.")
                if self.accepts_background_replies and not retained_draft:
                    followup = await self.next_background_reply()
                    if followup and followup.turn_id != attempted_followup:
                        attempted_followup = followup.turn_id
                        await self.accept_attached_prompt(followup)
                        continue
                if self.conversation_goal_armed and not retained_draft and not self.staged_images:
                    try:
                        goal_round = await self.next_conversation_goal_round()
                    except sqlite3.OperationalError:
                        self._recorded_notice("Conversation goal is waiting for the journal. Press Enter to retry.")
                    else:
                        if goal_round:
                            await self.run_conversation_goal_round(goal_round)
                            continue
                user_input = await self._prompt_session.prompt_async(
                    f"wairu [{self.session_id}]> ", **({"default": retained_draft} if retained_draft else {}),
                )
                attempted_followup = None

                draft = user_input.strip()
                if not draft:
                    retained_draft = ""
                    continue
                if draft.startswith("@"):
                    from wairu.repl.participants import participant_mention

                    if mention := await participant_mention(self, draft):
                        await self.process_input(mention)
                        retained_draft = ""
                        continue
                if interactive and not draft.startswith(("/", "!")):
                    if await self._pending_recorded_turn():
                        retained_draft = user_input
                        await self.process_input("/recovery")
                        console.print("[dim]Draft kept. Clear the line and use /recovery pick to choose an action.[/dim]")
                        continue
                    if self.needs_model_selection and not self.staged_images:
                        retained_draft = user_input
                        console.print("Choose a model to send this draft.")
                        await self.process_input("/model")
                        if not self.needs_model_selection:
                            console.print("[dim]Draft restored. Press Enter to send.[/dim]")
                        continue
                    from wairu.repl.route_picker import check_selected_effort, choose_route

                    try:
                        if not self.needs_model_selection:
                            await check_selected_effort(self)
                    except ValueError as exc:
                        retained_draft = user_input
                        console.print(str(exc), markup=False)
                        try:
                            await choose_route(self, PromptSession().prompt_async, provider=self.provider,
                                               effort_model=self.model)
                        except ValueError as problem:
                            console.print(str(problem), markup=False)
                        console.print("[dim]Draft kept. Press Enter when ready to send.[/dim]")
                        continue
                    retained_draft = ""
                await self.process_input(user_input, operator_shell=True)
                if draft.casefold().split(maxsplit=2) == ["/queue", "resume"]:
                    attempted_local = None
                if self._next_prompt_draft is not None:
                    retained_draft, self._next_prompt_draft = self._next_prompt_draft, None
                if (retained_draft and (selection := self.session_selection) is not None
                        and selection.session_id == self.session_id and selection.turn_id is not None):
                    self.session_selection = replace(selection, draft=retained_draft)

            except EOFError:
                # Ctrl+D - exit cleanly
                break
            except KeyboardInterrupt:
                # Ctrl+C - show hint
                console.print("\n[yellow]Interrupted. Type /quit to exit.[/yellow]")
                continue
            except Exception as e:
                display_error(f"Error: {e}")
                logger.exception("Error in REPL loop")

    @property
    def can_edit_terminal_draft(self) -> bool:
        return self._running and self._ui is None and sys.stdin.isatty() and sys.stdout.isatty()

    def stage_next_prompt(self, draft: str) -> str:
        if not self.can_edit_terminal_draft:
            return draft
        self._next_prompt_draft = draft
        return "Council discussion added to the draft. Press Enter to send."

    async def process_input(self, user_input: str, *, operator_shell: bool = False) -> None:
        """
        Process user input.

        Handles REPL commands (starting with /) or sends regular
        messages through the cognitive cycle.

        Args:
            user_input: The raw user input string
            operator_shell: Allow the ! shortcut at a local terminal prompt.
        """
        user_input = user_input.lstrip()

        if not user_input:
            return

        self._processing_input = True
        try:
            from wairu.repl.participants import participant_mention

            if operator_shell and user_input.startswith("!"):
                await self._handle_command(f"/shell {user_input[1:]}")
            elif user_input.startswith("/"):
                await self._handle_command(user_input)
            elif mention := await participant_mention(self, user_input):
                await self._handle_command(mention)
            else:
                await self._chat(user_input.rstrip())
        finally:
            self._processing_input = False

    def stage_image_attachment(self, path: str) -> dict[str, Any]:
        """Stage a local image for the next turn (F12, used by ``/image``).

        Loads and base64-encodes the image now (surfacing bad paths / oversize
        files immediately) and queues it; the next chat turn attaches it via
        the ``inline_images`` convention and then clears the queue.

        Args:
            path: Path to a local image file.

        Returns:
            ``{"path", "media_type", "count"}`` describing the staged image
            and how many images are now queued for the next turn.

        Raises:
            FileNotFoundError / ValueError: Propagated from image loading.
        """
        from wairu.plugins.builtin.media import load_inline_image
        from wairu.sessions.handoff_images import read_draft_image, validate_draft_images

        image = read_draft_image(path) if self.active_engine == "darwin" else load_inline_image(path)
        validate_draft_images((*self.staged_images, image))
        self._pending_attachments.append(image)
        return {
            "path": path,
            "media_type": image["media_type"],
            "count": len(self._pending_attachments),
        }

    @property
    def staged_images(self):
        return tuple(self._pending_attachments)

    async def stage_draft_image(self, path):
        from wairu.sessions.handoff_images import read_draft_image

        await self._stage_new_draft_image(lambda: read_draft_image(path))

    async def stage_clipboard_image(self, data, media_type, *, accept):
        from wairu.sessions.handoff_images import encode_draft_image

        await self._stage_new_draft_image(lambda: encode_draft_image(data, expected_type=media_type), accept=accept)

    async def _stage_new_draft_image(self, source, *, accept=None):
        from wairu.sessions.handoff_images import validate_draft_images

        current = self.staged_images

        def load():
            image = source()
            validate_draft_images((*current, image))
            return image

        image = await asyncio.to_thread(load)
        if accept is not None and not accept():
            raise ValueError("The draft changed before the clipboard paste finished. Paste again")
        if self.staged_images != current:
            raise ValueError("The staged images changed. Attach the file again")
        self.append_prepared_draft_images((image,))
        return image

    def append_prepared_draft_images(self, images):
        """Publish an already validated selection without yielding the owning loop."""
        self._pending_attachments.extend(images)

    def release_staged_images(self, selected):
        if selected and tuple(self._pending_attachments[:len(selected)]) == selected:
            del self._pending_attachments[:len(selected)]

    def remove_staged_image(self, position):
        if position is None:
            self._pending_attachments.clear()
        elif 1 <= position <= len(self._pending_attachments):
            self._pending_attachments.pop(position - 1)
        else:
            raise ValueError("Choose an image number from /image")

    async def manage_saved_draft(self, arguments, *, accept=None):
        from wairu.sessions.coding_handoff import restore_offloaded_images
        from wairu.sessions.saved_drafts import ConversationDrafts, parse_saved_draft_command

        action, name, text = parse_saved_draft_command(arguments)
        journal, workspace, parent = default_journal(), str(Path.cwd().resolve()), self.session_id
        store = ConversationDrafts(journal, workspace, parent, self._wairu_config_section("drafts"))
        if action == "list":
            rows = await asyncio.to_thread(store.list, name)
            if not rows:
                return "No matching saved drafts in this conversation."
            return "\n".join(("Saved drafts · /draft restore NAME", *(
                f"{row['name']} · {row['image_count']} images" for row in rows
            )))
        if action == "drop":
            return await asyncio.to_thread(store.drop, name)
        if action == "restore":
            if self.staged_images:
                raise ValueError("Clear the current staged images before restoring a draft")
            saved = await asyncio.to_thread(store.restore, name)
            if self.session_id != parent or str(Path.cwd().resolve()) != workspace or self.staged_images:
                raise ValueError("The conversation or attachments changed. Restore the draft again")
            return saved

        images = self.staged_images
        references = [image["saved_ref"] for image in images if "saved_ref" in image]
        prepared = images
        if references:
            restored = iter(await restore_offloaded_images(
                self._llmcore, journal, workspace, parent, self.llmcore_session_id, references,
            ))
            prepared = tuple(next(restored) if "saved_ref" in image else image for image in images)
        name = await asyncio.to_thread(store.save, name, text, prepared)
        message = f"Saved draft {name} · /draft restore {name}"
        if (self.session_id != parent or str(Path.cwd().resolve()) != workspace
                or self.staged_images != images or (accept is not None and not accept())):
            return message + " · current draft kept"
        self.release_staged_images(images)
        return message

    async def stage_saved_image(self, reference: str) -> str:
        from wairu.sessions.coding_handoff import restore_offloaded_images
        from wairu.sessions.handoff_images import MAX_IMAGES, require_vision_route

        if "/" in reference:
            from wairu.sessions.saved_dialogue_images import saved_dialogue_image

            if self._recorded_budget is not None or not (self._record_coding_turns or self.darwin_recording_enabled):
                raise ValueError("Open a recorded conversation with a direct vision route to stage a saved image")
            journal, workspace, parent = default_journal(), str(Path.cwd().resolve()), self.session_id
            image = await self._stage_new_draft_image(lambda: saved_dialogue_image(journal, workspace, parent, reference))
            return image["media_type"]
        if not self._record_coding_turns or self._recorded_budget is not None:
            raise ValueError("Open the recorded Lite conversation with a direct vision route")
        if not self._tool_dispatcher or not self._tool_dispatcher._supports_chat_field("require_inline_images"):
            raise ValueError("The active dispatcher needs llmcore support for required inline images")
        if len(self._pending_attachments) >= MAX_IMAGES:
            raise ValueError(f"Send or clear the {MAX_IMAGES} queued image attachments first")
        if any(image.get("saved_ref") == reference for image in self._pending_attachments):
            raise ValueError("This image is already queued")
        require_vision_route(self._llmcore, self.provider, self.model)
        [image] = await restore_offloaded_images(
            self._llmcore, default_journal(), str(Path.cwd().resolve()), self.session_id, self.llmcore_session_id, [reference],
        )
        self._pending_attachments.append({"saved_ref": reference})
        return image["media_type"]

    async def saved_dialogue_image_report(self, limit: str) -> str:
        from wairu.sessions.saved_dialogue_images import saved_dialogue_image_report

        return await asyncio.to_thread(saved_dialogue_image_report, default_journal(), str(Path.cwd().resolve()),
                                       self.session_id, limit)

    def attach_ui(self, ui: Optional[Any]) -> None:
        """Install (or clear) a full-screen TUI bridge (F2 "Full").

        The bridge receives this session's streaming events instead of the
        rich console:  ``token(delta)``, ``tool_activity(name, args, status)``,
        ``async approve(tool_def, args, context) -> bool``,
        ``assistant_message(text)``, ``error(text)``, ``usage(footer)``,
        ``todos(items)`` and ``system(markup)``.  Passing ``None`` restores the
        default terminal behavior.  Opt-in and separate from ``enable_tui``
        (which still controls whether streaming callbacks are wired at all).
        """
        self._ui = ui
        read_buffer = getattr(ui, "read_navigation_buffer", None) if getattr(ui, "read_buffer", False) else None
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.editor_buffer_check = getattr(ui, "check_editor_buffer", None)
            self._tool_dispatcher.editor_document_reader = read_buffer
            self._tool_dispatcher.editor_handoff = getattr(ui, "confirm_editor_edit", None)
            self._tool_dispatcher.program_editor = ui if getattr(ui, "approve_program", None) else None
            self._tool_dispatcher.start_shell_output = getattr(ui, "start_shell_output", None)
        if self._plugin_registry is not None and (lsp := self._plugin_registry.get("lsp")) is not None:
            lsp.read_buffer = read_buffer

    async def _handle_command(self, command: str) -> None:
        """Handle a REPL command."""
        try:
            should_continue = await self._command_handler.handle(command)
            if not should_continue:
                self._running = False
        except Exception as e:
            if is_credential_command(command):
                display_error("Credential command failed. Use /auth for key status.")
            else:
                display_error(f"Command error: {e}")
                logger.exception("Error handling slash command")

    @property
    def needs_model_selection(self) -> bool:
        from wairu.credentials import released_provider_needs_key

        if self.recorded_pool_name:
            return False
        if self._llmcore is None:
            return self._tool_dispatcher is None
        return not getattr(self._router, "enabled", False) and released_provider_needs_key(
            self._llmcore, self.provider,
        ) is not None

    def _has_classic_images(self) -> bool:
        return bool(self.staged_images) and not getattr(self._ui, "manages_draft_images", False)

    async def _prepare_classic_images(self, message: str) -> bool:
        """Keep the operator's caption and bytes until a vision route can take the draft."""
        from wairu.repl.route_picker import choose_route
        from wairu.sessions.handoff_images import VisionRouteUnavailable

        try:
            self.check_draft_image_route(message)
        except ValueError as exc:
            self._recorded_notice(str(exc))
            if self.can_edit_terminal_draft:
                self._next_prompt_draft = message
                if ((self.active_engine in ("lite", "darwin") or self.recorded_auto) and self._recorded_budget is None
                        and (self.needs_model_selection or isinstance(exc, VisionRouteUnavailable))):
                    try:
                        route = await choose_route(self, PromptSession().prompt_async, vision_required=True)
                    except ValueError as problem:
                        self._recorded_notice(str(problem))
                    else:
                        if route is not None:
                            self._recorded_notice("Draft restored. Press Enter to send with the staged images.")
                self._recorded_notice("Images stay staged. Use /image to inspect them or /image clear to remove them.")
            return False
        return True

    async def _chat(self, message: str, **options: Any) -> bool:
        if not self.recorded_auto:
            return await self._chat_turn(message, **options)
        engine = await self._recorded_auto_engine(message, options)
        with self.use_recorded_engine(engine):
            return await self._chat_turn(message, **options)

    async def _recorded_auto_engine(self, message: str, options: dict[str, Any], *, preview=False) -> str:
        from wairu.sessions.background_questions import BackgroundFollowup
        from wairu.sessions.conversation_goals import GoalRound
        from wairu.sessions.turn_submissions import TurnSubmission

        submission = options.get("submission")
        if isinstance(submission, BackgroundFollowup):
            return submission.engine
        if options.get("darwin_findings") is not None:
            return "darwin"
        if (isinstance(submission, (TurnSubmission, GoalRound)) or options.get("participant_guidance")
                or options.get("spec_workflow_scope")
                or self.required_check or self._required_edit_paths or self._swarm_needs_lite()):
            return "lite"
        images = options.get("draft_images") or (
            self.staged_images if submission is None and self._has_classic_images() else ()
        )
        if images:
            from wairu.sessions.handoff_images import can_snapshot_terminal_images

            if (self._wairu_config_section("darwin").get("repl_auto_images", True) is not True
                    or not can_snapshot_terminal_images(images)):
                return "lite"
        council = getattr(self, "_agent_council", None)
        council_engine = getattr(self, "_agent_council_engine", None) if council and council.remaining_calls else None
        if council_engine == "lite":
            return "lite"
        if not (self.darwin_recording_enabled and self.darwin_available
                and (council_engine == "darwin" or self._is_complex_goal(message))):
            return "lite"
        plan = await self._session_plan(execution=True)
        if plan_pin(plan) or plan.get("execution"):
            return "lite"
        manager = self._darwin_manager if preview else await self._ensure_repl_darwin_manager()
        if manager is None:
            return "darwin" if preview else "lite"
        if images:
            from wairu.sessions.darwin_stream import darwin_model_calls_metered

            if not darwin_model_calls_metered(manager):
                return "lite"
        return "darwin"

    async def _chat_turn(self, message: str, *, submission=None, selected_skill=None, swarm_task=False,
                         draft_images=None, model_prompt: str | None = None, spec_workflow_scope: dict | None = None,
                         participant_guidance: dict | None = None, darwin_findings: dict | None = None) -> bool:
        """
        Send a message through the cognitive cycle.

        This is the main interaction path with the Darwin agent.

        With TUI enabled, a :class:`StreamRenderer` (F2) shows a thinking
        spinner and then renders streamed tokens incrementally; tool calls
        print one-line activity entries as they execute.  The final message
        is always printed permanently after the live region clears, so
        transcript output is identical whether or not streaming happened.
        Returns whether the turn completed with a model reply.
        """
        if swarm_task and (
            self._tool_dispatcher is None or self._swarm is None
            or (self.active_engine != "lite" and not self._recorded_darwin_swarm())
        ):
            self._recorded_notice("Local workers require Lite or Darwin with repl_record_turns enabled.")
            return False
        if (spec_workflow_scope or {}).get("required_check") and (
            not self._record_coding_turns or self.active_engine != "lite" or self._tool_dispatcher is None
        ):
            self._recorded_notice("Start a recorded Lite session with wairu run --engine lite --record-turns to use a spec verifier.")
            return False
        if participant_guidance is not None:
            if self.active_engine == "darwin" and self.darwin_recording_enabled:
                if set(participant_guidance) & {"live", "consult"}:
                    self._recorded_notice("Use recorded Lite for live participant advice or consultations.")
                    return False
            elif not self._record_coding_turns:
                self._recorded_notice("Use a recorded Lite or Darwin conversation to work with participant advice.")
                return False
            else:
                from wairu.sessions.tool_dispatch import supports_request_guidance

                if not supports_request_guidance(self._llmcore):
                    self._recorded_notice("Participant advice requires a model client with request-local guidance.")
                    return False
        if pending := await self._pending_recorded_turn():
            self._recorded_notice(f"Turn {pending} is pending. Use /recovery to inspect it or /resume-turn to continue.")
            return False
        try:
            await self._follow_archive_binding()
        except ValueError as exc:
            self._recorded_notice(str(exc))
            return False
        if not draft_images and submission is None and self._has_classic_images():
            if not await self._prepare_classic_images(message):
                return False
        if self._record_coding_turns and (self.active_engine != "lite" or self._tool_dispatcher is None):
            if self.needs_model_selection:
                self._recorded_notice(
                    "No language model is configured. Use /model to choose a route or /auth to check key sources."
                )
            else:
                self._recorded_notice("Recorded interactive turns require the lite dispatcher")
            return False
        if not self._record_coding_turns:
            plan = await self._session_plan(execution=True)
            if plan_pin(plan) or plan.get("execution"):
                self._recorded_notice("This plan requires recorded Lite. Use /engine lite or reopen with --record-turns.")
                return False
        from wairu.repl.route_picker import check_selected_effort
        from wairu.sessions.darwin_dialogue import dialogue_refresh_retries

        darwin_reply = getattr(submission, "engine", None) == "darwin"
        try:
            listed_effort = False if darwin_reply else await check_selected_effort(self)
            refresh_retries = dialogue_refresh_retries(self._wairu_config_section("history")) if submission is None else 0
        except ValueError as exc:
            self._recorded_notice(str(exc))
            return False
        if selected := self._turn_engine.get():
            self._recorded_notice(f"Auto selected recorded {selected.title()}.")
        self._turn_count += 1
        if submission is None:
            self._record_turn("user", message)

        # F8: one-line Grimoire skill/recipe hint matched to this turn's intent
        # (no-op unless [wairu.grimoire.skills] is enabled). Planning hint only.
        await self._maybe_show_skill_suggestion(message)

        # F5: route this turn to a model tier (no-op unless enabled AND the
        # decision differs from the current model). Prints a subtle note.
        has_images = bool(draft_images or (submission is None and self._has_classic_images()))
        route = None if darwin_reply else self._maybe_route(message, require_vision=has_images)

        # Live thinking/streaming indicator if TUI enabled (F2).  The Textual
        # bridge (F2 "Full") owns its own live region, so the rich
        # ``StreamRenderer`` is suppressed when a bridge is attached — tokens
        # still stream, but into the bridge's widgets (see ``_on_stream_token``).
        renderer: Optional[StreamRenderer] = None
        if self.enable_tui and self._ui is None:
            renderer = StreamRenderer()
            self._stream_renderer = renderer
            renderer.start()

        previous_attempt = self._provider_attempts.latest
        pending_persona = self._persona_overlay_pending
        try:
            # S-3: scope this turn under ONE correlation id so events and
            # cost records emitted anywhere inside it (llmcore, semantiscan,
            # tool execution) can be attributed back to the turn.  No-op on
            # environments without llmcore.shared_events.
            self._turn_sequence = max(self._turn_sequence + 1, self._turn_count)
            correlation_id = f"repl-{self.session_id}-t{self._turn_sequence}"
            self._turn_correlation_ids[self._turn_count] = correlation_id
            cycle_options = {
                "route": route, **({"submission": submission} if submission is not None else {}),
                **({"selected_skill": selected_skill} if selected_skill is not None else {}),
                **({"swarm_task": True} if swarm_task else {}),
                **({"draft_images": draft_images} if draft_images else {}),
                **({"model_prompt": model_prompt} if model_prompt is not None else {}),
                **({"spec_workflow_scope": spec_workflow_scope} if spec_workflow_scope is not None else {}),
                **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
                **({"darwin_findings": darwin_findings} if darwin_findings is not None else {}),
                **({"listed_effort": listed_effort} if self.reasoning_effort is not None else {}),
            }
            with correlation_scope(correlation_id):
                for attempt in range(refresh_retries + 1):
                    try:
                        response = await self._run_cognitive_cycle(message, **cycle_options)
                        break
                    except DialogueAdvanced:
                        self._persona_overlay_pending = pending_persona
                        if attempt >= refresh_retries:
                            raise
                        self._recorded_notice("Conversation advanced. Refreshing this prompt's context.")

            if renderer is not None:
                renderer.stop()

            # Display response
            if isinstance(response, _UnavailableReply) and self._has_classic_images() and self.can_edit_terminal_draft:
                self._next_prompt_draft = message
            if response:
                if self._ui is not None:
                    self._ui.assistant_message(response)
                elif self.response_schema is not None or getattr(submission, "response_schema", None) is not None:
                    display_assistant_message(response, literal=True)
                else:
                    display_assistant_message(response)
                self._record_turn("assistant", response)

            # F2: compact plan panel when the todos plugin holds items.
            await self._maybe_show_todo_panel()

            # Render the completed turn footer once asynchronous work has settled.
            self._show_usage_footer()
            return not isinstance(response, _UnavailableReply)

        except StaleFollowup:
            if renderer is not None:
                renderer.stop()
            raise
        except UnsettledTurn as e:
            if renderer is not None:
                renderer.stop()
            if e.state in {"active_turn", "conversation_history_changed"} and submission is None:
                self._turn_count -= 1
                self._transcript.pop()
                if selected_skill is None:
                    if participant_guidance is not None:
                        reply_ids = ("--live" if "live" in participant_guidance else
                                     ",".join(row["request_id"] for row in participant_guidance["replies"]))
                        with_sources = ("sources" in participant_guidance or
                                        participant_guidance.get("live", {}).get("with_sources"))
                        source_flag = "--with-sources " if with_sources else ""
                        edits = "".join(f"--edit {shlex.quote(path)} " for path in participant_guidance.get("patch_paths", ()))
                        consult = "".join(f"--consult @{alias} " for alias in participant_guidance.get("consult", {}).get("members", ()))
                        message = f"/participants use {edits}{consult}{source_flag}{reply_ids} {message}"
                    if self.can_edit_terminal_draft:
                        self._next_prompt_draft = message
                    elif restore := getattr(self._ui, "restore_unsent_draft", None):
                        restore(message)
            await self._recorded_error(e, attempt=self._provider_attempts.since(previous_attempt))
            return False
        except Exception as e:
            if renderer is not None:
                renderer.stop()
            if detail := provider_failure(e, self._provider_attempts.since(previous_attempt), self.provider):
                await self._report_provider_failure(detail)
                return False
            if self._ui is not None:
                self._ui.error(f"Agent error: {e}")
            else:
                display_error(f"Agent error: {e}")
            logger.exception("Error in cognitive cycle")
            return False
        finally:
            self._stream_renderer = None

    async def _pending_recorded_turn(self):
        pending = await asyncio.to_thread(
            pending_interactive, default_journal(), str(Path.cwd().resolve()), self.session_id, include_darwin=True,
        )
        cfg = self._wairu_config_section("darwin")
        recording = cfg.get("repl_record_verifier") is True or cfg.get("repl_record_turns") is True
        if pending is None and (self._requested_session or recording or self.guarded_darwin):
            receipts = await self._darwin_verifier_receipts()
            if receipts.pending:
                return receipts.opening["turn_id"]
        return pending

    async def _refresh_reference_dirs(self) -> None:
        self._reference_dirs = await asyncio.to_thread(
            read_reference_dirs, default_journal(), str(Path.cwd().resolve()), self.session_id,
        )
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.reference_dirs = self._reference_dirs if self.active_engine == "lite" else ()

    def _permits_workspace_edits(self, workspace: str, parent: str) -> bool:
        return self._workspace_edit_scope == (workspace, parent)

    @property
    def tool_permission(self) -> str:
        return (WORKSPACE_EDIT_PERMISSION if self._permits_workspace_edits(str(Path.cwd().resolve()), self.session_id)
                else "ask")

    def set_tool_permission(self, mode: str) -> None:
        if mode == "ask":
            self._workspace_edit_scope = None
        elif mode == WORKSPACE_EDIT_PERMISSION:
            if not self._record_coding_turns or self.active_engine != "lite":
                raise ValueError("Workspace edit permission requires a recorded Lite conversation.")
            self._workspace_edit_scope = (str(Path.cwd().resolve()), self.session_id)
        else:
            raise ValueError("Use /permission [ask|workspace-edits].")

    def remembered_shell_profile(self) -> str | None:
        if self.active_engine == "lite" and self._record_coding_turns and self._tool_dispatcher is not None:
            return self._tool_dispatcher.remembered_shell_profile()
        return None

    def check_conversation_switch(self) -> None:
        if self._pending_attachments:
            raise ValueError("Clear staged images with /image clear before switching conversations.")
        if (not self._record_coding_turns
                and getattr(self._ui, "has_live_waiting_followups",
                            getattr(self._ui, "has_waiting_followups", False)) is True):
            raise ValueError("Unrecorded queued prompts belong to this terminal. Use /queue to send or remove them.")

    def select_conversation(self, selection: "SessionSelection", *, preserve_swarm: bool = False) -> None:
        """Reopen a workspace conversation through the terminal launcher."""
        self.check_conversation_switch()
        if (preserve_swarm and selection.session_id == self.session_id and selection.turn_id is not None
                and self._record_coding_turns and self._swarm is not None):
            selection = replace(selection, swarm_grant=self._swarm.terminal_grant())
        if self.recorded_auto:
            selection = replace(selection, engine="auto")
        self.session_selection = replace(selection, required_check_override=self._required_check_override)

    async def check_profile_reload(self) -> None:
        from wairu.repl.config_reload import check_conversation_reload

        if await self._pending_recorded_turn():
            raise ValueError("Settle the pending turn with /recovery before reloading.")
        self.check_conversation_switch()
        await asyncio.to_thread(check_conversation_reload, self)

    async def start_fresh_conversation(self, *, target_session: str | None = None, reloading: bool = False) -> str | None:
        """Save this conversation and request a new one from the local terminal launcher."""
        pending = None
        if reloading:
            await self.check_profile_reload()
            target_session = self.session_id
        else:
            self.check_conversation_switch()
            pending = await self._pending_recorded_turn()
        if not await self._save_session():
            raise ValueError("Could not save the current conversation. It is still open.")
        selection = FreshConversation(
            provider=self.provider,
            model=self.model,
            engine=self.active_engine,
            persona=self._active_persona.name if self._active_persona else None,
            router_enabled=self._router.enabled if self._router is not None else None,
            manual_route=self.manual_route,
            effort=self.reasoning_effort,
            listed_effort_required=self.listed_effort_required,
            worker_route=self._worker_route_preference,
            record_turns=self._lite_recording,
            budget=self._recorded_budget,
            pool=self.recorded_pool_name,
            previous_session=self.session_id,
            pending_turn=pending,
            target_session=target_session,
            reloading=reloading,
            tool_round_limit=self._tool_round_limit,
            required_check_override=self._required_check_override,
            tool_schema_budget_override=self._tool_schema_budget_override,
        )
        if reloading and self._prepare_profile_reload is not None:
            await self._prepare_profile_reload(selection)
        self.fresh_conversation = selection
        return pending

    @property
    def required_check(self) -> str | None:
        selection = self._required_check_selection
        return selection.command if selection else None

    @property
    def reserve_check_round(self) -> bool:
        return self._should_reserve_check_round()

    def _should_reserve_check_round(self, rounds: int | None = None) -> bool:
        selection = self._required_check_selection
        if selection is None or self.active_engine != "lite":
            return False
        if selection.reserve_round is not None:
            return selection.reserve_round
        return bool(self._required_edit_paths) and reserve_final_check_after_edits(
            self._wairu_config_section("protocol"), self.tool_round_limit if rounds is None else rounds,
        )

    @property
    def check_tail_lines(self) -> int | None:
        selection = self._required_check_selection
        return selection.output_tail_lines if selection else None

    def _supports_interactive_verifier(self) -> bool:
        return self._record_coding_turns or self.active_engine == "darwin"

    async def select_required_check(self, value: str) -> str | None:
        """Set the exact verifier for subsequent turns or manage the checkout default."""
        if not value:
            return self.required_check
        if not self._supports_interactive_verifier():
            raise ValueError("Start recorded Lite or use /engine darwin to configure a required check.")
        action = value.casefold()
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if action == "save":
            await asyncio.to_thread(
                write_workspace_check, journal, workspace, self.required_check, reserve_round=self.reserve_check_round,
                output_tail_lines=self.check_tail_lines,
            )
        elif action == "default":
            self._required_check_selection = await asyncio.to_thread(read_workspace_check_selection, journal, workspace)
            self._required_check_override = None
        elif action == "off":
            self._required_check_selection = None
            self._required_check_override = False
        elif action in {"reserve", "unreserve"}:
            if self.active_engine == "darwin":
                raise ValueError("Interactive Darwin runs the verifier at completion. Reservation settings apply to Lite.")
            if not (selection := self._required_check_selection):
                raise ValueError("Set a shell command with /verify COMMAND first.")
            if action == "reserve":
                self._reserved_check_fields(self.tool_round_limit)
            self._required_check_selection = self._required_check_override = replace(
                selection, reserve_round=action == "reserve",
            )
        elif (parts := action.split())[:1] == ["--tail-lines"]:
            if not (selection := self._required_check_selection):
                raise ValueError("Set a shell command with /verify COMMAND first.")
            if len(parts) != 2 or not re.fullmatch(r"[0-9]{1,4}", parts[1]):
                raise ValueError("Use /verify --tail-lines N with 1 to 2000 lines, or 0 for the default preview.")
            lines = int(parts[1])
            if lines and not valid_check_tail_lines(lines):
                raise ValueError("Use /verify --tail-lines N with 1 to 2000 lines, or 0 for the default preview.")
            self._required_check_selection = self._required_check_override = replace(selection, output_tail_lines=lines or None)
        elif valid_check_command(value):
            selection = self._required_check_selection
            self._required_check_selection = self._required_check_override = RequiredCheckSelection(
                value, reserve_round=selection.reserve_round if selection and self._record_coding_turns else None,
            )
        else:
            raise ValueError("Enter a nonempty shell command of at most 8192 characters.")
        return self.required_check

    async def _session_plan(self, *, execution=False):
        return await asyncio.to_thread(
            read_plan, default_journal(), str(Path.cwd().resolve()), self.session_id, execution=execution,
        )

    def _read_history_handoff(self):
        from wairu.sessions.coding_handoff import preview_handoff

        return preview_handoff(
            self._llmcore, default_journal(), str(Path.cwd().resolve()), self.session_id, self.llmcore_session_id,
        )

    async def compaction_anchor(self):
        from wairu.repl.compaction_commands import supports_lite_compaction
        from wairu.sessions.coding_handoff import capture_compaction_anchor

        if self._llmcore is None or not supports_lite_compaction(self):
            return None
        return await asyncio.to_thread(
            capture_compaction_anchor, default_journal(), str(Path.cwd().resolve()),
            self.session_id, self.llmcore_session_id,
        )

    async def compact_history(self, keep_recent, *, preview=False, commit=None, summarize=False, focus=None,
                              offload_images=False, anchor=None):
        from wairu.repl.compaction_commands import supports_lite_compaction
        from wairu.sessions.coding_handoff import review_live_handoff

        if self._llmcore is None or not supports_lite_compaction(self):
            raise ValueError("Compaction requires Lite or recorded Auto with a session store")
        if offload_images and not self._record_coding_turns:
            raise ValueError("Saved image references require recorded Lite turns")
        summarize = summarize or focus is not None
        route, budget = None, None
        if summarize:
            if not self._record_coding_turns:
                raise ValueError("Model summaries require recorded Lite turns. Use /compact for a local extract.")
            settings = self._wairu_config_section("compaction")
            route = settings.get("summary_route")
            if not isinstance(route, str) or not route.strip():
                raise ValueError("Set wairu.compaction.summary_route to select the summary model.")
            budget = self._recorded_budget or settings.get("summary_budget")
        scope = (
            self._llmcore, default_journal(), str(Path.cwd().resolve()), self.session_id, self.llmcore_session_id,
        )
        reviewed = await review_live_handoff(
            *scope, keep_recent, commit, recorded=self._record_coding_turns, summary_route=route,
            budget=budget, offload_images=offload_images, anchor=anchor, summary_focus=focus,
        )
        if preview or summarize or commit:
            return reviewed
        return await review_live_handoff(
            *scope, keep_recent, reviewed["proposal"], recorded=self._record_coding_turns,
            offload_images=offload_images, anchor=anchor,
        )

    async def review_session_plan(self, arguments):
        if not self._record_coding_turns or self.active_engine not in ("lite", "auto"):
            raise ValueError("Planning requires recorded Lite or Auto. Start with --record-turns.")
        view = await plan_command(default_journal(), str(Path.cwd().resolve()), self.session_id, arguments)
        return format_plan(view)

    def goal_driver_view(self):
        return self._goal_driver.view if self._goal_driver else {"state": "idle"}

    def _conversation_goal(self):
        from wairu.sessions.conversation_goals import ROUNDS_PER_RUN, ConversationGoal

        rounds = self._wairu_config_section("goals").get("conversation_rounds_per_run", ROUNDS_PER_RUN)
        return ConversationGoal(default_journal(), str(Path.cwd().resolve()), self.session_id, rounds_per_run=rounds)

    async def conversation_goal_command(self, action, objective="", *, rounds=None):
        from wairu.sessions.conversation_goals import format_conversation_goal

        store = self._conversation_goal()
        if action == "status":
            goal = await asyncio.to_thread(store.read)
        else:
            if not self._record_coding_turns:
                raise ValueError("Conversation goal rounds require recorded Lite or Auto.")
            if action in {"start", "resume"} and self.response_schema is not None:
                raise ValueError("Use an ordinary text conversation for goal rounds.")
            goal = await asyncio.to_thread(store.control, action, objective, promote=self.response_schema is None, rounds=rounds)
            self.conversation_goal_armed = goal["id"] if action in {"start", "resume"} or goal.get("promoted") else None
        text = format_conversation_goal(goal, armed=bool(goal and goal["id"] == self.conversation_goal_armed))
        return "Previous conversation goal completed.\n" + text if goal and goal.get("promoted") else text

    async def upcoming_goals(self, action="list", identifier=None, value=None, *, expected=None):
        store = self._conversation_goal()
        if action == "list":
            return await asyncio.to_thread(store.upcoming), None
        if not self._record_coding_turns:
            raise ValueError("Upcoming goal rounds require recorded Lite or Auto.")
        entries, started = await asyncio.to_thread(
            store.change_upcoming, action, identifier, value, can_start=self.response_schema is None, expected=expected,
        )
        if started is not None:
            self.conversation_goal_armed = started["id"]
        return entries, started

    async def upcoming_goal_command(self, arguments):
        from wairu.sessions.conversation_goals import format_conversation_goal, format_upcoming_goals, parse_upcoming_goal

        action, identifier, value = parse_upcoming_goal(arguments)
        if action == "list":
            view = await asyncio.to_thread(self._conversation_goal().queue_view)
            return format_upcoming_goals(view["entries"], start_requested=view["start_requested"])
        entries, started = await self.upcoming_goals(action, identifier, value)
        if started is None:
            return format_upcoming_goals(entries)
        return format_conversation_goal(started, armed=True)

    async def next_conversation_goal_round(self):
        from wairu.sessions.conversation_goals import format_conversation_goal

        armed = self.conversation_goal_armed
        if armed is None:
            return None
        if not self._can_run_conversation_goals:
            self.conversation_goal_armed = None
            self._recorded_notice("Use /goal resume in a recorded Lite or Auto text conversation.")
            return None
        try:
            store = self._conversation_goal()
            round_ = await asyncio.to_thread(store.next_round, armed)
            if round_ is not None:
                return round_ if self.conversation_goal_armed == armed else None
            goal = await asyncio.to_thread(store.read)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if self.conversation_goal_armed != armed:
                return None
            if _is_contention(exc):
                raise
            self.conversation_goal_armed = None
            self._recorded_notice(f"Conversation goal stopped: {exc}")
            return None
        if self.conversation_goal_armed == armed and (
            goal is None or goal["id"] != armed or goal["phase"] not in {"active", "pending"}
        ):
            self.conversation_goal_armed = None
            self._recorded_notice(format_conversation_goal(goal, armed=False))
        return None

    async def run_conversation_goal_round(self, selection):
        if self.conversation_goal_armed != selection.goal_id:
            return False
        result = False
        try:
            if not self._can_run_conversation_goals:
                return False
            result = await self._chat(selection.text, submission=selection)
            return result
        finally:
            if not result and self.conversation_goal_armed == selection.goal_id:
                self.conversation_goal_armed = None

    @property
    def _can_run_conversation_goals(self):
        return self._record_coding_turns and self.response_schema is None

    @property
    def accepts_queued_goal_start(self):
        return self._can_run_conversation_goals and self.accepts_attached_prompts and not self.needs_model_selection

    async def next_queued_goal_round(self):
        return await asyncio.to_thread(self._conversation_goal().next_queued_round)

    async def accept_queued_goal_round(self, selection):
        if not self.accepts_queued_goal_start:
            return False
        result = await self._chat(selection.text, submission=selection)
        if result:
            self.conversation_goal_armed = selection.goal_id
        return result

    async def arm_goal(self, arguments):
        return await self._foreground_goal_driver().arm(arguments)

    def _foreground_goal_driver(self):
        from wairu.sessions.foreground_goals import ForegroundGoalDriver

        if not self._record_coding_turns or self.active_engine != "lite":
            raise ValueError("Goal rounds require --engine lite --record-turns")
        if self._goal_driver is None:
            self._goal_driver = ForegroundGoalDriver(
                default_journal(), str(Path.cwd().resolve()), self.session_id, self.config_path,
                local_idle=self._goal_idle, notify=self._goal_notice, worker_capture=self._worker_trace_capture(),
            )
        return self._goal_driver

    async def accept_queued_verified_goal(self):
        from wairu.sessions.goal_run_requests import next_goal_run
        from wairu.sessions.verified_goals import GoalRevisionChanged

        if self.active_engine != "lite" or not self._goal_idle() or (self._goal_driver is not None and self._goal_driver.running):
            return
        request = await asyncio.to_thread(next_goal_run, default_journal(), str(Path.cwd().resolve()), self.session_id)
        if request is not None and self._goal_idle() and self.accepts_attached_prompts:
            driver = self._foreground_goal_driver()
            if not driver.running:
                try:
                    await driver.arm_queued(request)
                except GoalRevisionChanged:
                    pass

    def _goal_idle(self):
        ready = getattr(self._ui, "goal_idle", None)
        return not self._processing_input and (ready is None or ready())

    async def _goal_notice(self, view):
        from rich.markup import escape

        from wairu.sessions.foreground_goals import format_goal_driver

        if self._ui is not None:
            self._ui.system(escape(format_goal_driver(view)))

    @property
    def accepts_attached_prompts(self):
        if self._wairu_config_section("protocol").get("accept_attached_prompts") is not True:
            return False
        if self.active_engine == "darwin":
            return (self.can_admit_response_schema("darwin") and self._llmcore is not None
                    and not self._darwin_unavailable and not self.needs_model_selection)
        return self._record_coding_turns and self._tool_dispatcher is not None

    @property
    def can_admit_local_followups(self) -> bool:
        if self.active_engine == "darwin":
            return (not self._record_coding_turns and self.darwin_available
                    and getattr(self._ui, "requires_recorded_darwin", False) is not True)
        return self._record_coding_turns and self._tool_dispatcher is not None

    def recorded_followup_queue(self):
        from wairu.sessions.followups import ConversationFollowups

        if self._record_coding_turns or (self.active_engine == "darwin"
                                       and getattr(self._ui, "requires_recorded_darwin", False) is not True):
            return ConversationFollowups(default_journal(), str(Path.cwd().resolve()), self.session_id)
        return None

    async def run_recorded_followup(self, request) -> bool:
        queue = self.recorded_followup_queue()
        if queue is None or not self.can_admit_local_followups:
            self._recorded_notice("Use Darwin or recorded Lite to run saved follow-ups.")
            return False
        images = await asyncio.to_thread(queue.images_for, request)
        return await self._chat(request.text, submission=request, draft_images=images)

    async def _run_classic_followup(self, queue, request) -> bool:
        try:
            if await self.run_recorded_followup(request):
                return True
        except StaleFollowup:
            return True
        except (KeyboardInterrupt, asyncio.CancelledError):
            await self._pause_classic_followups(queue)
            raise
        except (OSError, ValueError, sqlite3.Error) as exc:
            display_error(f"Could not run the queued prompt. {exc}")
        await self._pause_classic_followups(queue)
        return False

    async def _pause_classic_followups(self, queue) -> None:
        try:
            if await asyncio.to_thread(queue.update, "pause", hold=False):
                self._recorded_notice("Follow-ups paused. Use /queue resume when ready.")
        except (OSError, ValueError, sqlite3.Error):
            display_error("Could not persist the paused queue. Inspect it with /queue.")

    def _require_draft_image_route(self, route):
        if self.active_engine == "darwin" and self._recorded_budget is None:
            from wairu.sessions.handoff_images import require_vision_model, require_vision_route

            if self._llmcore is None:
                raise ValueError("Select a direct vision model for image attachments")
            require = require_vision_route if self._turn_engine.get() == "darwin" else require_vision_model
            require(self._llmcore, route.provider if route else self.provider, route.model if route else self.model)
            return
        if (self.active_engine != "lite" and not self._record_coding_turns
                or self._tool_dispatcher is None or self._recorded_budget is not None):
            raise ValueError("Use a direct Lite or Darwin vision route without a parent budget to send images")
        self._tool_dispatcher.require_attachment_route(
            route.provider if route else self.provider, route.model if route else self.model,
        )

    def check_draft_image_route(self, prompt):
        route = self._maybe_route(prompt, announce=False, require_vision=True)
        if (self.recorded_auto and self.darwin_recording_enabled and self._recorded_budget is None
                and self._llmcore is not None):
            from wairu.sessions.handoff_images import require_vision_route

            require_vision_route(self._llmcore, route.provider if route else self.provider,
                                 route.model if route else self.model)
        else:
            self._require_draft_image_route(route)

    @property
    def accepts_background_replies(self):
        return bool(self._background_engines())

    def _background_engines(self):
        enabled = self._wairu_config_section("protocol").get("background_questions", False)
        darwin = self._wairu_config_section("darwin")
        engines = []
        if self._record_coding_turns and self._tool_dispatcher is not None and enabled is True:
            engines.append("lite")
        darwin_owner = self.active_engine == "darwin" or (self.active_engine == "auto" and self._record_coding_turns)
        if darwin_owner and self.darwin_recording_enabled and darwin.get("repl_background_questions", enabled) is True:
            engines.append("darwin")
        return tuple(engines)

    def background_question_store(self):
        from wairu.sessions.background_questions import ConversationQuestions

        if not self.accepts_background_replies:
            raise ValueError("Enable background questions in the recorded turn profile")
        return ConversationQuestions(default_journal(), str(Path.cwd().resolve()), self.session_id)

    async def next_background_reply(self):
        from wairu.sessions.background_questions import next_background_followup

        return await asyncio.to_thread(
            next_background_followup, default_journal(), str(Path.cwd().resolve()), self.session_id,
            engine=self._background_engines(),
        )

    async def next_attached_prompt(self):
        from wairu.sessions.turn_submissions import next_submission

        if self.accepts_attached_prompts:
            request = await asyncio.to_thread(
                next_submission, default_journal(), str(Path.cwd().resolve()), self.session_id,
                engine="darwin" if self.active_engine == "darwin" else "lite",
            )
            if request is not None:
                return request
        return await self.next_background_reply() if self.accepts_background_replies else None

    async def accept_attached_prompt(self, submission) -> bool:
        from wairu.sessions.background_questions import BackgroundFollowup

        enabled = (submission.engine in self._background_engines()
                   if isinstance(submission, BackgroundFollowup) else self.accepts_attached_prompts)
        if self.active_engine == "darwin" and not isinstance(submission, BackgroundFollowup):
            enabled = enabled and getattr(submission, "include_darwin", False)
        if enabled:
            return await self._chat(submission.text, submission=submission)
        return False

    async def _find_archive_binding(self, *, fallback=False):
        return await asyncio.to_thread(
            archived_binding, default_journal(), str(Path.cwd().resolve()), self.session_id,
            self.llmcore_session_id, fallback=fallback,
        )

    async def _follow_archive_binding(self, *, fallback=False, validate=False):
        archive = await self._find_archive_binding(fallback=fallback)
        if archive is None:
            return
        destination = archive["destination_session"]
        switched = destination != self.llmcore_session_id
        if switched or validate:
            await verify_archive_binding(self._llmcore, archive)
        if switched:
            if self._swarm is not None:
                self._swarm.set_enabled(False)
            self.llmcore_session_id = destination
            await self._rebuild_transcript_from_llmcore()
            if self._tool_dispatcher is not None:
                self._tool_dispatcher.attach_session(destination)
            self._recorded_notice(f"Continuing from the verified history of turn {archive['turn_id']}")

    def _recorded_notice(self, message: str) -> None:
        if self._ui is None:
            display_system_message(message)
        else:
            self._ui.system(message)

    def _check_detached_review_credentials(self, routes) -> None:
        from wairu.sessions.operator_swarm_jobs import require_detached_credentials

        require_detached_credentials(self, lambda: routes)

    async def _provider_recovery_hint(self) -> str:
        picker = (getattr(self._ui, "has_recovery_picker", False) is True
                  or (self._ui is None and sys.stdin.isatty() and sys.stdout.isatty()))
        return await self.turn_recovery.provider_failure_hint(picker=picker)

    async def _report_provider_failure(self, detail: str) -> None:
        logger.warning("%s", detail)
        if self._record_coding_turns:
            with suppress(OSError, ValueError, sqlite3.Error):
                if await self._pending_recorded_turn():
                    detail += "\n" + await self._provider_recovery_hint()
        self._recorded_notice(detail)

    async def _recorded_error(self, error: UnsettledTurn, *, attempt: ProviderAttempt | None = None) -> None:
        detail = str(error)
        if error.state == "provider_outcome_unknown":
            if attempt and attempt.status_code is not None and attempt.status_code >= 400:
                detail = self._format_llm_error(error, attempt)
            detail += "\n" + await self._provider_recovery_hint()
        elif error.state == "outcome_unknown" and self._record_coding_turns:
            detail += " Use /archive-review to inspect the verified prefix and outstanding effects."
        elif error.state == "background_review_credentials":
            detail += " Use /resume-turn after resolving the credential."
        elif error.state == "pool_cooling_down":
            detail += " Use /recovery to inspect the deadline."
        elif error.state == BUDGET_ADMISSION_BUSY:
            detail += " Use /resume-turn to check the original reservation before continuing."
        message = f"{error.state}: {detail}"
        if self._ui is not None and error.state in {
            "provider_outcome_unknown", "budget_denied", "budget_unconfirmed", "planning_unavailable", BUDGET_ADMISSION_BUSY,
        }:
            self._ui.error(message)
        else:
            self._recorded_notice(message)

    def _recorded_binding(
        self, policy: str | None = None, *, managed_source: bool = False, frozen_swarm_preset: bool = False,
        frozen_council_preset: bool = False,
        frozen_worker_tools: bool = False, frozen_darwin_workers: bool = False,
        frozen_nested_worker_guidance: bool = False,
        frozen_nested_read_policy: bool = False,
        frozen_interactive_compaction: bool = False,
        frozen_recent_source_policy: bool = False,
        frozen_context_retry_limit: bool = False,
        frozen_dialogue_policy: bool = False,
        frozen_dialogue_lookup: bool = False,
        frozen_argument_repair: bool = False,
        frozen_saved_text_catalog: bool = False,
        config: dict[str, Any] | None = None,
        project_context: ProjectContextSnapshot | None = None,
        max_tool_rounds: int = DEFAULT_TOOL_ROUNDS,
        max_output_tokens: int | None = None,
        response_token_reserve: int | None = None,
        reasoning_tokens: int = 0,
        tool_limit_synthesis: int | None = None,
        offload_shell_feedback: bool | int | None = None,
        offload_file_feedback: bool | int = False,
        legacy_shell_feedback_config: bool = False,
        legacy_check_reservation_config: bool = False,
        legacy_tool_cutoff_config: bool = False,
    ) -> str:
        if project_context is None:
            project_context = ProjectContextSnapshot() if self._scoped_recorded_instructions() else self._project_snapshot
        if managed_source:
            project = project_context.instructions
        elif policy in RECORDED_PROJECT_BINDINGS:
            project = project_context.binding
        else:
            project = project_context.prompt
        config = self._config if config is None else config
        if response_token_reserve is not None and isinstance(config, dict):
            context = config.get("context_management")
            if isinstance(context, dict) and "reserved_response_tokens" in context:
                config = dict(config)
                remaining = {key: value for key, value in context.items() if key != "reserved_response_tokens"}
                if remaining:
                    config["context_management"] = remaining
                else:
                    config.pop("context_management")
        if (policy == RECORDED_SQLITE_CONNECTION_BINDING and isinstance(config, dict)
                and isinstance(storage := config.get("storage"), dict)
                and isinstance(sqlite_options := storage.get("sqlite"), dict)):
            # Connection tuning can change at reopen. Preserve the store binding.
            config, storage = dict(config), dict(storage)
            remaining = {key: value for key, value in sqlite_options.items()
                         if key not in {"journal_mode", "busy_timeout_ms"}}
            if remaining:
                storage["sqlite"] = remaining
            else:
                storage.pop("sqlite")
            if storage:
                config["storage"] = storage
            else:
                config.pop("storage")
        nested_keys = set()
        if frozen_nested_worker_guidance:
            nested_keys.add("nested_worker_guidance")
        if frozen_nested_read_policy:
            nested_keys.update(("nested_read_policy", "nested_read_targets", "nested_findings", "nested_findings_opening_read",
                                "nested_findings_allow_prose",
                                "nested_findings_repair_excerpt_bytes", "nested_findings_synthesis_excerpt_bytes"))
        if (nested_keys and isinstance(config, dict)
                and isinstance(settings := config.get("wairu"), dict)
                and isinstance(subagents := settings.get("subagents"), dict) and nested_keys.intersection(subagents)):
            wairu = dict(settings)
            remaining = {key: value for key, value in subagents.items() if key not in nested_keys}
            if remaining:
                wairu["subagents"] = remaining
            else:
                wairu.pop("subagents")
            config = dict(config)
            if wairu:
                config["wairu"] = wairu
            else:
                config.pop("wairu")
        if (frozen_worker_tools or frozen_darwin_workers) and isinstance(config, dict) and isinstance(settings := config.get("wairu"), dict):
            from wairu.sessions.deferred_tools import without_worker_tool_schema_settings

            config = dict(config)
            wairu = without_worker_tool_schema_settings(settings) if frozen_worker_tools else settings
            if frozen_darwin_workers:
                wairu = {key: value for key, value in wairu.items() if key != "swarm_darwin"}
            if wairu:
                config["wairu"] = wairu
            else:
                config.pop("wairu", None)
        if isinstance(config, dict) and isinstance(settings := config.get("wairu"), dict):
            protocol = settings.get("protocol")
            frozen_keys = {"max_tool_rounds", "max_output_tokens", "reasoning_tokens", "offload_file_feedback", "stream_text",
                           "coding_pool_input_limit", "direct_input_window_preflight",
                           "compact_tool_annotations", "compact_numbered_feedback", "interactive_native_response_repair",
                           "revisioned_line_patches",
                           "required_read_page_defaults", "focus_required_edit_after_repeated_reads",
                           LAST_EDIT_SOURCE_BYTES, LAST_EDIT_REFRESH_BYTES, LAST_EDIT_GROUP_LIMIT,
                           LAST_EDIT_GROUP_REQUEST_LOCAL, LAST_EDIT_GROUP_RETRY, LAST_EDIT_WHOLE_FILE_READS,
                           "revisioned_file_reads",
                           "tool_schema_eager",
                           "tool_search_exact_names",
                           *RESERVED_CHECK_FIELDS}
            if response_token_reserve is not None:
                frozen_keys.add("reserve_output_context")
            if not legacy_shell_feedback_config:
                frozen_keys.add("offload_shell_feedback")
            if not legacy_check_reservation_config:
                frozen_keys.add(AUTOMATIC_CHECK_RESERVATION_KEY)
            if not legacy_tool_cutoff_config:
                frozen_keys.add("retry_truncated_tool_proposal")
            if frozen_argument_repair:
                frozen_keys.update({"native_argument_repair_hint", "native_argument_nested_repair_hint",
                                    "native_argument_enum_repair_hint", "native_patch_group_repair_hint",
                                    "native_patch_group_repair_scope", "retry_argument_at_boundary"})
            if frozen_saved_text_catalog:
                frozen_keys.add("saved_text_requires_selector")
            if isinstance(protocol, dict) and frozen_keys.intersection(protocol):
                # These policies are bound by the turn or by its individual requests.
                wairu = dict(settings)
                other = {key: value for key, value in protocol.items() if key not in frozen_keys}
                if other:
                    wairu["protocol"] = other
                else:
                    wairu.pop("protocol")
                config = dict(config)
                if wairu:
                    config["wairu"] = wairu
                else:
                    config.pop("wairu")
        if (isinstance(config, dict)
                and isinstance(settings := config.get("wairu"), dict)
                and isinstance(compaction := settings.get("compaction"), dict)
                and (frozen_interactive_compaction or frozen_context_retry_limit or frozen_recent_source_policy)):
            wairu = dict(settings)
            admitted = {"interactive_threshold_tokens", "interactive_threshold_bytes", "interactive_reopen_text_reads",
                        "interactive_reopen_grep", "interactive_reopen_numbered_lines",
                        "interactive_coalesce_saved_text_pages", "interactive_saved_text_address_hints",
                        "interactive_reopen_shell_commands", "interactive_tokenizer", "interactive_tokenizer_timeout_ms",
                        "interactive_tokenizer_offload_feedback", "interactive_retire_stale_sources",
                        "keep_recent"} if frozen_interactive_compaction else set()
            if frozen_recent_source_policy:
                admitted.update({"retire_recent_sources", "retire_whole_file_sources", "retire_search_sources",
                                 "retire_summary_sources", "summary_live_max_bytes", "summary_live_max_paths",
                                 "recent_live_max_bytes", "recent_live_max_paths", "recent_live_grep",
                                 "prior_live_max_turns"})
            if frozen_context_retry_limit:
                admitted.add("max_context_retries")
            other = {key: value for key, value in compaction.items() if key not in admitted}
            if other:
                wairu["compaction"] = other
            else:
                wairu.pop("compaction")
            config = dict(config)
            if wairu:
                config["wairu"] = wairu
            else:
                config.pop("wairu")
        if ((frozen_swarm_preset or frozen_council_preset) and isinstance(config, dict)
                and isinstance(settings := config.get("wairu"), dict)):
            # Admitted presets live in the turn scope. Catalog edits affect
            # future grants. Other runtime policy stays bound to this turn.
            wairu = dict(settings)
            for feature, frozen in (("swarm", frozen_swarm_preset), ("council", frozen_council_preset)):
                if frozen and isinstance(section := settings.get(feature), dict):
                    other = {key: value for key, value in section.items() if key != "presets"}
                    if other:
                        wairu[feature] = other
                    else:
                        wairu.pop(feature)
            config = {**config, "wairu": wairu}
        if (frozen_dialogue_policy and isinstance(config, dict)
                and isinstance(settings := config.get("wairu"), dict)
                and isinstance(darwin := settings.get("darwin"), dict)):
            from wairu.sessions.darwin_dialogue import DIALOGUE_POLICY_KEYS

            wairu = dict(settings)
            other = {key: value for key, value in darwin.items() if key not in DIALOGUE_POLICY_KEYS}
            if other:
                wairu["darwin"] = other
            else:
                wairu.pop("darwin", None)
            config = {**config, "wairu": wairu}
        if (frozen_dialogue_lookup and isinstance(config, dict)
                and isinstance(settings := config.get("wairu"), dict)
                and isinstance(history := settings.get("history"), dict)):
            wairu = dict(settings)
            other = {key: value for key, value in history.items()
                     if key not in {"lookup", "lookup_candidates", "lookup_limit", "lookup_bytes"}}
            if other:
                wairu["history"] = other
            else:
                wairu.pop("history", None)
            config = {**config, "wairu": wairu}
        return contract_digest({
            "config": config,
            **({"reference_dirs": self._reference_dirs} if self._reference_dirs else {}),
            **({"max_tool_rounds": max_tool_rounds} if max_tool_rounds != DEFAULT_TOOL_ROUNDS else {}),
            **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}),
            **({"response_token_reserve": response_token_reserve} if response_token_reserve is not None else {}),
            **({"reasoning_tokens": reasoning_tokens} if reasoning_tokens else {}),
            **({"tool_limit_synthesis": tool_limit_synthesis} if tool_limit_synthesis is not None else {}),
            **({"offload_shell_feedback": offload_shell_feedback} if offload_shell_feedback else {}),
            **({"offload_file_feedback": offload_file_feedback} if offload_file_feedback else {}),
            "project_context": project,
            "engine": self.active_engine,
            "provider": self.provider, "model": self.model,
            "persona": self._active_persona.name if self._active_persona else None,
        })

    def _matches_recorded_binding(self, expected, policy=None, **options) -> bool:
        if self._matches_recorded_binding_version(expected, policy, **options):
            return True
        # Older recordings included these admission-only preferences in their digest.
        protocol = self._wairu_config_section("protocol")
        check_modes = (False, True) if AUTOMATIC_CHECK_RESERVATION_KEY in protocol else (False,)
        cutoff_modes = (False, True) if "retry_truncated_tool_proposal" in protocol else (False,)
        return any(
            self._matches_recorded_binding_version(
                expected, policy, legacy_check_reservation_config=check, legacy_tool_cutoff_config=cutoff, **options,
            )
            for check, cutoff in product(check_modes, cutoff_modes) if check or cutoff
        )

    def _matches_recorded_binding_version(self, expected, policy=None, **options) -> bool:
        if self._recorded_binding(policy, **options) == expected:
            return True
        config = self._config
        wairu = config.get("wairu") if isinstance(config, dict) else None
        protocol = wairu.get("protocol") if isinstance(wairu, dict) else None
        compaction = wairu.get("compaction") if isinstance(wairu, dict) else None
        if (options.get("frozen_context_retry_limit") and isinstance(compaction, dict) and "max_context_retries" in compaction
                and self._recorded_binding(policy, **{**options, "frozen_context_retry_limit": False}) == expected):
            return True
        if not expected or not isinstance(protocol, dict):
            return False
        # Earlier interactive hosts hashed this setting before their turns could use it.
        legacy_shell_feedback = "offload_shell_feedback" in protocol and not options.get("offload_shell_feedback")
        if legacy_shell_feedback and self._recorded_binding(policy, legacy_shell_feedback_config=True, **options) == expected:
            return True
        # Recorded turns always use the coding loop and each provider attempt
        # binds its transport. Older configuration digests include these preferences.
        fixed = {key: value for key, value in protocol.items()
                 if key not in ("tool_loop", "stream_tools", "max_tool_rounds")}
        for loop, streaming in product(("coding", "legacy", None), (None, False, True)):
            preferences = {key: value for key, value in (("tool_loop", loop), ("stream_tools", streaming))
                           if value is not None}
            candidate = {**config, "wairu": {**wairu, "protocol": {**fixed, **preferences}}}
            if self._recorded_binding(policy, config=candidate, **options) == expected:
                return True
            if legacy_shell_feedback and self._recorded_binding(
                policy, config=candidate, legacy_shell_feedback_config=True, **options,
            ) == expected:
                return True
        return False

    def _scoped_instructions(self) -> bool:
        from wairu.workspace_instructions import scoped_instructions_enabled

        return scoped_instructions_enabled(
            self._wairu_config_section("project"), default=self._scoped_instructions_default,
        )

    def _scoped_recorded_instructions(self) -> bool:
        return self._record_coding_turns and self._scoped_instructions()

    def _interactive_question_version(self, planning):
        from wairu.sessions.user_questions import BACKGROUND_QUESTION_VERSION, QUESTION_FORM_VERSION

        if (self.accepts_background_replies or self._wairu_config_section("protocol").get("interactive_questions") is True
                ) and self._tool_dispatcher.supports_interactive_questions():
            return BACKGROUND_QUESTION_VERSION if self.accepts_background_replies and not planning else QUESTION_FORM_VERSION
        return None

    @staticmethod
    def _with_plan(prompt, plan, planning):
        if planning:
            return f"{planning_instruction(plan)}\n\nUser request:\n{prompt}"
        if accepted := plan.get("execution"):
            return f"Accepted plan revision {accepted['revision']}\n\n{plan_document(plan)}\n\nUser request:\n{prompt}"
        return prompt

    async def inspect_context(self, arguments: str) -> str:
        from wairu.repl.context_recovery import RECOVERY_OPTION, inspect_context_recovery
        from wairu.repl.context_view import format_context, format_saved_context

        draft = arguments.strip()
        fields = draft.split(maxsplit=1)
        if fields[:1] == [RECOVERY_OPTION]:
            return await asyncio.to_thread(
                inspect_context_recovery, default_journal(), str(Path.cwd().resolve()),
                self.session_id, self.llmcore_session_id, fields[1] if len(fields) == 2 else "",
            )
        if not draft:
            workspace = str(Path.cwd().resolve())
            if self.active_engine == "darwin" or self.recorded_auto:
                return await asyncio.to_thread(
                    inspect_context_recovery, default_journal(), workspace,
                    self.session_id, self.llmcore_session_id, darwin_only=self.active_engine == "darwin",
                    latest=self.recorded_auto,
                )
            from wairu.sessions.context_observation import read_live_context, read_prepared_native_context, read_saved_context

            details = await read_live_context(self._llmcore, self.llmcore_session_id)
            native = await read_prepared_native_context(workspace, self.session_id, self.llmcore_session_id)
            suffix = f"\nPrepared wire input · {native}" if native else ""
            if details is not None:
                return format_context(details.model_dump()) + suffix
            if saved := await read_saved_context(workspace, self.session_id, self.llmcore_session_id):
                return format_saved_context(*saved) + suffix
            return ("No context from a completed interaction in this process. Use /context DRAFT to preview "
                    "or /context --recovery to inspect recorded decisions.") + suffix
        usage = "Use /context [--route INSTANCE:MODEL ...] [--text] [--track] DRAFT"
        references = []
        show_text = False
        track = False
        while draft:
            flag, *rest = draft.split(maxsplit=1)
            if flag == "--text" and not show_text:
                show_text = True
                draft = rest[0] if rest else ""
            elif flag == "--track" and not track:
                track = True
                draft = rest[0] if rest else ""
            elif flag == "--route":
                reference = rest[0].split(maxsplit=1) if rest else []
                if not reference:
                    raise ValueError(usage)
                references.append(reference[0])
                draft = reference[1] if len(reference) == 2 else ""
            else:
                if flag == "--":
                    draft = rest[0] if rest else ""
                break
        if not draft:
            raise ValueError(usage)
        routes = []
        if references:
            from wairu.repl.model_catalog import MODEL_ID
            from wairu.repl.route_picker import route_candidates, split_model_reference

            if len(references) > 8:
                raise ValueError("Compare up to eight configured routes per draft.")
            configured = route_candidates(self)
            for reference in references:
                instance, _, model = split_model_reference(reference, configured)
                if instance is None or not MODEL_ID.fullmatch(model) or not model.isprintable():
                    raise ValueError(usage + ". Use /provider list to see configured instances.")
                if (instance, model) in routes:
                    raise ValueError(f"Duplicate context route {instance}:{model}")
                routes.append((instance, model))
        return await self.preview_draft_context(draft, routes=routes, show_text=show_text, track=track)

    async def preview_draft_context(self, draft, *, routes=(), show_text=False, compact=False, track=False) -> str:
        if pending := await self._pending_recorded_turn():
            raise ValueError(f"Resume the pending turn with wairu run --resume-turn {pending}")
        automatic = self.recorded_auto
        engine = self.active_engine
        if automatic:
            engine = await self._recorded_auto_engine(draft, {"draft_images": self.staged_images}, preview=True)
        if engine == "darwin":
            if track:
                raise ValueError("Tracking is available for recorded Lite drafts. Use /engine lite to track this draft.")
            from wairu.repl.darwin_context import preview_darwin_context

            return await preview_darwin_context(self, draft, routes=routes, show_text=show_text, compact=compact,
                                                automatic=automatic)
        with self.use_recorded_engine(engine):
            report = await self._preview_lite_context(draft, routes=routes, show_text=show_text, compact=compact, track=track)
        return "Auto preview · recorded Lite\n" + report if automatic and not compact else report

    async def _preview_lite_context(self, draft, *, routes, show_text, compact, track) -> str:
        from llmcore.exceptions import RequiredContextOverflow

        from wairu.repl.context_view import (
            MANAGED_PREVIEW_NOTE, POOL_PREVIEW_NOTE, format_alternate_context, format_context, format_guarded_limits,
            format_pool_context, memory_preview_excerpt, memory_preview_row,
            pressure_rows,
        )
        from wairu.sessions.spending import preview_card_coding_quote

        if self.active_engine != "lite" or self._tool_dispatcher is None or self._llmcore is None:
            raise ValueError("Draft context preview requires the Lite dispatcher")
        if track and not self._record_coding_turns:
            raise ValueError("Tracking a draft requires recorded Lite turns")
        if (archive := await self._find_archive_binding()) and archive["destination_session"] != self.llmcore_session_id:
            raise ValueError("Reopen this session to inspect context on its archived continuation")
        workspace = Path.cwd().resolve()
        tracked = None
        if self._record_coding_turns:
            boundary = await self._settled_history_boundary()
            if track or boundary:
                history = await saved_history(
                    self._llmcore, self.llmcore_session_id, allow_empty=track, for_archive=track, settled_boundary=boundary,
                )
            if track:
                from wairu.sessions.trace_draft import DraftContext

                tracked = DraftContext.start(
                    (str(workspace), self.session_id, self.llmcore_session_id), history["archive_digest"], draft,
                )
        pool = balance = quote = None
        pool_input_limit = 0
        omissions = []
        if self.recorded_pool_name and not routes:
            if self._pending_attachments:
                raise ValueError("Guarded pool turns require text-only input. Remove staged images to preview this draft.")
            if getattr(self._llmcore, "supports_guarded_chat_pools", False) is not True:
                raise ValueError("This llmcore build lacks saved guarded pools")
            require_guarded_chat(self._llmcore, stream=True)
            from wairu.sessions.pool_input import configured_pool_input_limit, require_pool_input_policy

            pool_input_limit = configured_pool_input_limit(self._wairu_config_section("protocol"))
            if pool_input_limit:
                require_pool_input_policy(self._llmcore, input_limit=pool_input_limit)
                omissions.append(POOL_PREVIEW_NOTE)
            ledger = BudgetLedger(default_journal(), str(workspace))
            balance = await asyncio.to_thread(ledger.status, self._recorded_budget)
            if self._recorded_pool is not None:
                pool = self._recorded_pool
                pool.require_current(self._llmcore, balance["output_token_limit"])
            else:
                pool = CodingPool.preview(self._llmcore, self.recorded_pool_name, balance["output_token_limit"])
        guidance = planning = swarm_scope = None
        dialogue_tool = None
        handoff = await asyncio.to_thread(self._read_history_handoff)
        compaction = None
        questions = ()
        memory_block = ""
        roots = await asyncio.to_thread(read_reference_dirs, default_journal(), str(workspace), self.session_id)
        message = with_reference_dirs(draft, roots)
        if roots:
            omissions.append(f"Reference directories · {len(roots)} · Lite read access")
        if self._wairu_config_section("memory").get("long_term"):
            from wairu.long_term_memory import preview_memory_from_registry

            recall = await preview_memory_from_registry(self._plugin_registry, draft)
            slot = "prompt" if self._tool_dispatcher.system_message_sent else "system_prompt"
            omissions.append(memory_preview_row(recall.report(slot)))
            if recall.block:
                if show_text:
                    omissions.extend(memory_preview_excerpt(recall.block))
                if slot == "prompt":
                    message = f"{recall.block}\n\n{message}"
                else:
                    memory_block = recall.block
        message = self._with_pending_persona(message)
        if self._record_coding_turns:
            from wairu.sessions.automatic_compaction import compaction_policy
            from wairu.sessions.user_questions import (
                BACKGROUND_QUESTION_TOOL, BACKGROUND_QUESTION_VERSION, QUESTION_FORM_TOOL, QUESTION_TOOL,
            )

            plan = await self._session_plan(execution=True)
            planning = plan_pin(plan)
            message = self._with_plan(message, plan, planning)
            if self._scoped_recorded_instructions():
                from wairu.workspace_instructions import capture_workspace_instructions

                guidance = (await asyncio.to_thread(capture_workspace_instructions, workspace))["text"] or None
            if version := self._interactive_question_version(planning):
                questions = (QUESTION_TOOL, QUESTION_FORM_TOOL)
                if version == BACKGROUND_QUESTION_VERSION:
                    questions += (BACKGROUND_QUESTION_TOOL,)
            if not planning and (lookup := await self._dialogue_lookup_admission(
                default_journal(), str(workspace), self.session_id,
            )) is not None:
                from wairu.sessions.dialogue_lookup import dialogue_lookup_definition

                dialogue_tool = dialogue_lookup_definition(
                    default_journal(), str(workspace), self.session_id, before_turn=None,
                    client=self._llmcore, admission=lookup,
                )
            if self._swarm is not None and not planning:
                swarm_scope = self._swarm.recorded_scope()
            compaction = compaction_policy(self._wairu_config_section("compaction"), interactive=True)
            if compaction and routes:
                omissions.append("Automatic compaction runs at send time. Published handoffs are included here.")
            if not planning and offload_shell_feedback_from_config(self._wairu_config_section("protocol")):
                omissions.append("Later requests can use excerpts backed by complete shell output artifacts.")
        elif self._scoped_instructions():
            from wairu.workspace_instructions import capture_workspace_instructions

            guidance = (await asyncio.to_thread(capture_workspace_instructions, workspace))["text"] or None
        prior, dialogue = await self._lite_prior_dialogue(workspace, guidance, draft)
        if prior:
            from wairu.sessions.darwin_dialogue import lite_dialogue_guidance

            guidance = lite_dialogue_guidance(guidance, prior)
            omissions.append(f"Prior Darwin dialogue · {len(dialogue['sources'])} exchanges · {dialogue['bytes']} bytes")
        if routes and self._recorded_budget is not None:
            omissions.append("This estimate uses the local window. Guarded input limits and prices are evaluated at send time.")
        if any("saved_ref" in image for image in self._pending_attachments):
            omissions.append("Saved image references are resolved against the committed handoff at send time.")
        if any("data" in image or "url" in image for image in self._pending_attachments):
            omissions.append("Staged image positions are included. Image token costs require provider accounting.")
        protocol = self._wairu_config_section("protocol")
        capped_turn = self._record_coding_turns and not planning and self._recorded_budget is None
        output_limit = max_output_tokens_from_config(protocol) if capped_turn else None
        reserve = recorded_response_token_reserve(self._llmcore, output_limit, protocol)
        instance = model = pressure_preview = None
        if not routes:
            route = self._maybe_route(draft, announce=False, require_vision=bool(self.staged_images))
            if route is not None:
                instance, model = route.provider, route.model
            elif self.manual_route or self.staged_images:
                instance, model = self.provider, self.model
            if self._recorded_budget is not None and pool is None:
                if self._pending_attachments:
                    raise ValueError("Budgeted interactive turns require text-only input. Remove staged images to preview this draft.")
                instance, model = instance or self.provider, model or self.model
                ledger = BudgetLedger(default_journal(), str(workspace))
                balance = await asyncio.to_thread(ledger.status, self._recorded_budget)
                quote = preview_card_coding_quote(self._llmcore, instance, model, balance["output_token_limit"])
                if quote is None:
                    omissions.append(MANAGED_PREVIEW_NOTE)
                else:
                    instance, model = quote.configured_instance, quote.model
            if compaction and balance is not None and pool is None and quote is None:
                omissions.append("Automatic compaction uses the verified endpoint window at send time.")
            elif compaction:
                from wairu.sessions.automatic_compaction import preview_context_pressure

                exact = (
                    self._recorded_budget is not None or (route is None and self.manual_route)
                    or output_limit is not None
                )
                pressure_preview = partial(
                    preview_context_pressure, self._llmcore, default_journal(), str(workspace), self.session_id,
                    self.llmcore_session_id, compaction, exact=exact, pool_input_limit=pool_input_limit,
                    response_token_reserve=reserve,
                )
        try:
            details, tools, pressure = await self._tool_dispatcher.preview_context(
                message, self._build_repl_system_prompt(memory_block=memory_block), workspace=workspace,
                recorded=self._record_coding_turns, planning=planning, questions=questions,
                swarm_scope=swarm_scope, attachments=tuple(self._pending_attachments), handoff=handoff,
                guidance=guidance, omissions=omissions, automatic_handoff=bool(compaction),
                provider=instance, model=model, pool=pool, routes=routes, pressure_preview=pressure_preview,
                draft_context=tracked,
                guarded_input_limit=quote.input_limit if quote is not None else None,
                pool_input_limit=pool_input_limit,
                response_token_reserve=reserve,
                offload_file_feedback=offload_file_feedback_from_config(self._wairu_config_section("protocol")),
                revisioned_line_patches=(self._record_coding_turns and not planning
                                         and getattr(self._ui, "requires_editor_buffer_check", False) is not True
                                         and revisioned_line_patches_from_config(self._wairu_config_section("protocol"))),
                **({"dialogue_tool": dialogue_tool} if dialogue_tool is not None else {}),
            )
        except RequiredContextOverflow as exc:
            if quote is None:
                if reserve is None:
                    raise
                return (f"Required input needs {exc.required_input:,} tokens with {exc.available_input:,} available locally. "
                        f"Reserved for output · {reserve:,} tokens.")
            return (f"{format_guarded_limits(quote, balance)}\n"
                    f"Required input needs {exc.required_input:,} tokens with {exc.available_input:,} available locally.")
        if tracked is not None:
            current = await saved_history(self._llmcore, self.llmcore_session_id, allow_empty=True, for_archive=True)
            if not tracked.matches((str(Path.cwd().resolve()), self.session_id, self.llmcore_session_id),
                                   current["archive_digest"], draft):
                raise ValueError("Conversation history changed during preview. Run /context again.")
            if not tracked.routes:
                raise ValueError("Tracking requires at least one prepared route.")
            self._tracked_context = tracked
            omissions.append("Draft tracked for the next matching prompt. Read the comparison with /trace context latest.")
        if pressure is not None:
            omissions.extend(pressure_rows(pressure))
        if pool is not None:
            return format_pool_context(pool.name, balance, details, tools=tools, omissions=omissions, show_text=show_text,
                                       pool_input_limit=pool_input_limit)
        if routes:
            return format_alternate_context(details, tools=tools, omissions=omissions, show_text=show_text, compact=compact)
        text = format_context(details, tools=tools, omissions=omissions, show_text=show_text)
        return f"{format_guarded_limits(quote, balance)}\n{text}" if quote is not None else text

    @contextmanager
    def _one_turn_swarm(self, spending=None):
        from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT, swarm_batch_limit

        swarm = self._swarm
        if swarm.enabled:
            yield
            return
        options = {"worker_default": self.worker_route} if self.worker_route else {}
        if self._record_coding_turns or self._recorded_darwin_swarm():
            if limit := swarm_batch_limit(self._wairu_config_section("subagents").get(SWARM_BATCH_LIMIT, 0)):
                options[SWARM_BATCH_LIMIT] = limit
        if spending:
            swarm.set_enabled(
                True, budget_id=self._recorded_budget, guarded_streams=True,
                routes=None if self.worker_route else [spending[1].grant], **options,
            )
        else:
            swarm.set_enabled(True, **options)
        try:
            yield
        finally:
            swarm.set_enabled(False)

    async def _settled_history_boundary(self):
        from wairu.sessions.session_history import latest_settled_history

        return await asyncio.to_thread(
            latest_settled_history, default_journal(), str(Path.cwd().resolve()), self.session_id, self.llmcore_session_id,
        )

    async def _lite_prior_dialogue(self, workspace: Path, guidance: str | None,
                                   query: str) -> tuple[str | None, dict | None]:
        from wairu.sessions.darwin_dialogue import DialogueRecall, bind_dialogue, capture_dialogue, dialogue_limits
        from wairu.sessions.tool_dispatch import supports_request_guidance
        from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

        config = self._wairu_config_section("darwin")
        turns, limit = dialogue_limits(config)
        available = MAX_GUIDANCE_BYTES - (len(guidance.encode("utf-8")) + 2 if guidance else 0)
        if not turns or not limit or available <= 0:
            return None, None
        dialogue = await asyncio.to_thread(
            capture_dialogue, default_journal(), str(workspace), self.session_id, None, self._llmcore,
            turns=turns, byte_limit=min(limit, available), query=query, recall=DialogueRecall.from_config(config),
        )
        if dialogue is None:
            return None, None
        text, receipt = bind_dialogue("", dialogue)
        if text and not supports_request_guidance(self._llmcore):
            raise ValueError("The installed llmcore cannot carry prior dialogue into this Lite request.")
        return text or None, receipt

    async def _dialogue_lookup_admission(self, journal, workspace: str, parent: str) -> dict | None:
        from wairu.sessions.darwin_dialogue import dialogue_limits
        from wairu.sessions.dialogue_lookup import lookup_admission

        if not all(dialogue_limits(self._wairu_config_section("darwin"))):
            return None
        return await asyncio.to_thread(
            lookup_admission, journal, workspace, parent, self.llmcore_session_id, self._wairu_config_section("history"),
        )

    async def _open_recorded_turn(
        self, display_prompt, prompt, system_prompt, options, *, history, submission=None, memory_recall=None,
        swarm_task=False, staged_images=(), spec_workflow_scope=None, participant_guidance=None, observed_dialogue=None,
    ):
        from wairu.sessions.automatic_compaction import compaction_policy
        from wairu.sessions.coding_receipts import EDITOR_HANDOFF_VERSION
        from wairu.sessions.headless_compaction import interactive_compaction_policy, interactive_tokenizer_destination
        from wairu.sessions.headless_prompt import CHECK_SPELL, CHECKPOINT_SPELL
        from wairu.sessions.memory_recall import bind_recall
        from wairu.sessions.numbered_read_guidance import numbered_read_guidance_options
        from wairu.sessions.provider_replay import buffered_retry_opening
        from wairu.sessions.stored_response import stored_response_opening

        receipts = CodingReceipts(
            default_journal(), str(Path.cwd().resolve()), parent=self.session_id,
            stream=submission.turn_id if submission is not None else None,
        )
        protocol = self._wairu_config_section("protocol")
        keep_wal = keep_coding_journal_open_from_config(protocol)
        async with AsyncExitStack() as capture, receipts.coordinate_interactive(keep_wal=keep_wal):
            if getattr(submission, "queued", False) and submission != await self.next_queued_goal_round():
                raise JournalConflict("The queued goal changed before the round opened.")
            response_fields = {}
            requested = getattr(submission, "response_schema", None)
            schema = ResponseSchema.from_record(requested) if requested is not None else self.response_schema
            if schema is not None:
                runtime = self._require_grimoire_runtime()
                system_prompt += "\n\n" + runtime.render("wairu/headless/response_schema", schema=schema.text)
                response_fields = {"response_schema": schema.record,
                                   "response_repair_instruction": runtime.render("wairu/headless/response_repair")}
                native_repair = protocol.get("interactive_native_response_repair", False)
                if type(native_repair) is not bool:
                    raise ValueError("[wairu.protocol].interactive_native_response_repair must be a boolean.")
                if native_repair:
                    response_fields["native_response_repair"] = True
            plan = await self._session_plan(execution=True)
            planning = plan_pin(plan)
            accepted = plan.get("execution")
            max_tool_rounds = self.tool_round_limit
            if self._required_edit_paths:
                if planning or not max_tool_rounds:
                    raise UnsettledTurn("required_edit_unavailable", "Required edits need an editing turn with file tools.")
                response_fields["required_edit_paths"] = self._required_edit_paths
                response_fields["required_edit_version"] = REQUIRED_EDIT_VERSION
                response_fields.update(read_edit_recovery_fields(protocol))
            if spec_check := (spec_workflow_scope or {}).get("required_check"):
                if planning or max_tool_rounds < 2:
                    raise UnsettledTurn("invalid_spec_verifier", "A verified spec implementation needs editing mode and at least two tool rounds.")
                timeout = spec_workflow_scope.get("required_check_timeout")
                system_prompt += "\n\n" + self._require_grimoire_runtime().render(
                    CHECK_SPELL, command=verifier_prompt_command(spec_check, None, timeout, scoped=True),
                )
                response_fields.update(required_check=spec_check, reserve_check_round=True,
                                       reserved_check_guidance=True, verifier_only_run_command=True)
                response_fields.update(local_verifier_fallback_fields(protocol, scoped=True))
                if timeout is not None:
                    response_fields["required_check_timeout"] = timeout
            elif spec_workflow_scope is None and self.required_check is not None and not planning and participant_guidance is None:
                try:
                    if self.reserve_check_round:
                        response_fields.update(self._reserved_check_fields(max_tool_rounds))
                        response_fields["reserve_check_round"] = True
                except ValueError as exc:
                    raise UnsettledTurn("invalid_tool_round_limit", str(exc)) from exc
                runtime = self._require_grimoire_runtime()
                check_spell = (CHECKPOINT_SPELL if "check_after_rounds" in response_fields
                               and "check_checkpoint_command" not in response_fields else CHECK_SPELL)
                system_prompt += "\n\n" + runtime.render(
                    check_spell, command=verifier_prompt_command(
                        self.required_check, self.check_tail_lines,
                        scoped=response_fields.get("verifier_only_run_command") is True,
                    ),
                )
                response_fields["required_check"] = self.required_check
                if self.check_tail_lines is not None:
                    response_fields["required_check_tail_lines"] = self.check_tail_lines
            if "required_check" in response_fields:
                from wairu.sessions.python_failure_sites import python_verifier_site_fields
                from wairu.sessions.pytest_output import pytest_verifier_case_fields

                response_fields.update(verifier_supervision_fields(protocol))
                response_fields.update(verifier_edit_observation_fields(protocol))
                response_fields.update(python_verifier_site_fields(protocol))
                response_fields.update(pytest_verifier_case_fields(protocol))
            if (not planning and schema is None and protocol.get("stream_tools") is True
                    and self._moderation_guard is None and self._recorded_budget is None):
                response_fields["output_limit_redraft"] = output_limit_redraft_from_config(protocol)
            if self._required_edit_paths and "required_check" in response_fields:
                response_fields["required_edit_version"] = REQUIRED_EDIT_CHECK_GUIDANCE_VERSION
                response_fields.update(last_edit_recovery_fields(
                    protocol, reserves_check=response_fields.get("reserve_check_round", False), rounds=max_tool_rounds,
                ))
            if planning and not self._tool_dispatcher.supports_planning():
                raise UnsettledTurn(
                    "planning_unavailable", "Planning requires native tool feedback from the configured llmcore route",
                )
            prompt = self._with_plan(prompt, plan, planning)
            observation = (
                bind_recall(*memory_recall, prompt=prompt, system_prompt=system_prompt) if memory_recall else None
            )
            settings = self._wairu_config_section("compaction")
            compaction = compaction_policy(settings, admit_feedback_retry=True, interactive=True)
            rolling = interactive_compaction_policy(settings)
            if rolling and not self._tool_dispatcher.supports_interactive_compaction():
                raise UnsettledTurn("context_recovery_unavailable", "Interactive compaction requires llmcore active history handoffs")
            if rolling and rolling.get("native_tokenizer") and self._recorded_budget is None and not planning:
                if destination := interactive_tokenizer_destination(self._llmcore, options):
                    rolling["tokenizer_destination"] = destination
            spending = None
            budget_fields = {}
            direct_turn = not planning and self._recorded_budget is None
            output_limit = max_output_tokens_from_config(protocol) if direct_turn else None
            reserve = recorded_response_token_reserve(self._llmcore, output_limit, protocol)
            reasoning_tokens = reasoning_tokens_from_config(protocol, output_limit) if direct_turn else 0
            if reasoning_tokens:
                provider = options.get("provider") or self.provider
                model = options.get("model") or self.model or self._llmcore.get_provider(provider).default_model
                self._tool_dispatcher.recorded_output_options(
                    output_limit, provider, model, None, reasoning_tokens=reasoning_tokens,
                )
                options = {**options, "provider": provider, "model": model}
            if self._recorded_budget is not None:
                if options.get("attachments"):
                    raise UnsettledTurn("contract_changed", "Budgeted interactive turns require text-only input")
                reactive = bool(compaction and compaction.get("reactive"))
                if reactive and any(
                    key in compaction for key in ("retry_target", "max_request_images", "max_encoded_image_bytes")
                ):
                    raise UnsettledTurn(
                        "context_recovery_unavailable", "Budgeted context recovery requires the original text route",
                    )
                budget_fields["budget_id"] = self._recorded_budget
                if self.recorded_pool_name:
                    from wairu.sessions.pool_input import configured_pool_input_limit, require_pool_input_policy

                    cap = configured_pool_input_limit(protocol)
                    input_policy = require_pool_input_policy(self._llmcore, input_limit=cap) if cap else None
                    cooldown_recovery = getattr(self._llmcore, "supports_guarded_pool_cooldown_recovery", False) is True
                    admitted = self._recorded_pool
                    if (cap or cooldown_recovery) and admitted and not admitted.destination_bindings():
                        admitted = admitted.bind_destinations(self._llmcore)
                    spending = await prepare_coding_pool(
                        self._llmcore, receipts, self._recorded_budget, self.recorded_pool_name,
                        admitted=admitted, reactive=reactive, input_policy=input_policy, input_limit=cap,
                        bind_destinations=cooldown_recovery,
                    )
                    budget_fields.update(pool_name=self.recorded_pool_name, budget_pool=asdict(spending[1]))
                    if cooldown_recovery:
                        budget_fields["pool_cooldown_recovery"] = True
                    if cap:
                        budget_fields.update(pool_input_limit=cap, pool_input_policy=input_policy)
                else:
                    provider = options.get("provider") or self.provider
                    model = options.get("model") or self.model
                    effort = self.reasoning_effort if self.manual_route and (provider, model) == (self.provider, self.model) else None
                    spending = await bind_coding_spend(
                        self._llmcore, receipts, self._recorded_budget,
                        provider=provider, model=model, effort=effort, reactive=reactive,
                    )
                    budget_fields["budget_route"] = spending[1].record()
                if compaction and compaction["auto"] == "model" and "summary_budget" not in compaction:
                    compaction = {**compaction, "summary_budget": self._recorded_budget}
            if swarm_task and not planning:
                capture.enter_context(self._one_turn_swarm(spending))
            restricted = spec_workflow_scope is not None or participant_guidance is not None
            swarm_scope = None
            if self._swarm is not None and not planning and not restricted:
                swarm_scope = await asyncio.to_thread(self._swarm.admit_recorded_scope)
            council = getattr(self, "_agent_council", None)
            if getattr(self, "_agent_council_engine", "lite") not in ("lite", "auto"):
                council = None
            private_council_scope = None
            if council is not None and not planning and not restricted:
                from wairu.repl.council_tool import admit_private_council_scope

                private_council_scope = await asyncio.to_thread(admit_private_council_scope, self, council)
            frozen_swarm_preset = bool(swarm_scope and swarm_scope.get("worker_preset"))
            frozen_council_preset = bool(private_council_scope and private_council_scope.get("launch"))
            frozen_worker_tools = bool(swarm_scope and swarm_scope.get("worker_tool_schema"))
            frozen_darwin_workers = bool(swarm_scope and swarm_scope.get("darwin_worker_policy"))
            frozen_nested_worker_guidance = bool(swarm_scope and "nested_worker_system" in swarm_scope)
            frozen_nested_read_policy = bool(swarm_scope and "nested_read_policy" in swarm_scope)
            context_options = {}
            from wairu.sessions.swarm_source_retirement import (
                recent_source_retirement_enabled,
                source_history_options,
            )

            if not planning:
                recent = recent_source_retirement_enabled(settings, self._llmcore)
                context_options["retire_recent_sources"] = recent
                context_options.update(source_history_options(settings, recent, rolling, self._llmcore))
                if "recent_live_source_limits" in context_options:
                    from wairu.sessions.prior_live_sources import prior_live_turn_limit

                    if maximum := prior_live_turn_limit(settings):
                        context_options["prior_live_source_turns"] = maximum
                summary_retirement = (settings or {}).get("retire_summary_sources", True)
                if type(summary_retirement) is not bool:
                    raise ValueError("wairu.compaction.retire_summary_sources must be a boolean")
                if summary_retirement:
                    from wairu.sessions.summary_live_sources import live_limits

                    context_options["summary_source_history"] = True
                    if limits := live_limits(settings):
                        context_options["summary_live_limits"] = limits
            from wairu.sessions.context_retry_evidence import direct_input_window_from_config

            direct_input_window = not self.recorded_pool_name and direct_input_window_from_config(
                protocol, reactive=bool(compaction and compaction.get("reactive")),
            )
            if direct_input_window:
                context_options["direct_input_window"] = True
            if not planning and not compact_tool_annotations_from_config(protocol):
                context_options["compact_tool_annotations"] = False
            offload = not planning and offload_shell_feedback_from_config(protocol)
            if offload:
                context_options["offload_shell_feedback"] = offload
            file_offload = not planning and offload_file_feedback_from_config(protocol)
            argument_options = foreground_argument_repair_options(protocol, self._llmcore) if not planning else {}
            if not planning:
                context_options["compact_numbered_feedback"] = compact_numbered_feedback_from_config(protocol)
                context_options["saved_text_requires_selector"] = saved_text_requires_selector_from_config(protocol)
            if file_offload:
                context_options["offload_file_feedback"] = file_offload
            if compaction and compaction.get("reactive"):
                from wairu.sessions.reactive_compaction import pin_retry_target, require_reactive_context

                require_reactive_context(self._llmcore, image_limits=bool(
                    compaction.get("max_request_images") or compaction.get("max_encoded_image_bytes"),
                ), input_window=direct_input_window)
                if route := compaction.get("retry_target"):
                    context_options["context_retry_target"] = pin_retry_target(self._llmcore, route)
            instruction_options = {}
            if self._scoped_recorded_instructions():
                from wairu.workspace_instructions import capture_workspace_instructions

                instruction_options["workspace_instructions"] = await asyncio.to_thread(
                    capture_workspace_instructions, Path.cwd(),
                )
            if _includes_recorded_dialogue(submission) and not restricted:
                text, dialogue = await self._lite_prior_dialogue(
                    Path(receipts.workspace), instruction_options.get("workspace_instructions", {}).get("text"), display_prompt,
                )
                if dialogue is not None:
                    instruction_options["prior_dialogue"] = dialogue
                    options = {**options, "request_guidance": text or ""}
                if text and swarm_scope and swarm_scope["allow_fork"]:
                    share_dialogue = self._wairu_config_section("darwin").get("repl_history_fork_swarm", True)
                    if type(share_dialogue) is not bool:
                        raise ValueError("[wairu.darwin].repl_history_fork_swarm must be a boolean.")
                    if share_dialogue:
                        instruction_options["swarm_fork_dialogue"] = True
                if submission is None and not planning and (lookup := await self._dialogue_lookup_admission(
                    receipts.journal, receipts.workspace, receipts.parent,
                )) is not None:
                    instruction_options["dialogue_lookup"] = lookup
            questions = {}
            if version := self._interactive_question_version(planning):
                questions = {"interactive_questions": True, "question_version": version}
            editor_guard = getattr(self._ui, "requires_editor_buffer_check", False) is True
            editor_handoff = getattr(self._ui, "requires_editor_edit_handoff", False) is True
            if max_tool_rounds and not (planning or restricted or editor_guard or editor_handoff):
                response_fields.update(revisioned_file_read_fields(protocol, named_edits=bool(self._required_edit_paths)))
                if revisioned_line_patches_from_config(protocol):
                    response_fields["revisioned_line_patches"] = True
            if (participant_guidance or {}).get("patch_paths") and (
                planning or editor_guard or editor_handoff
            ):
                raise UnsettledTurn("participant_patch_scope", "Use a direct workspace turn to review participant patches.")
            editor_reader = self._tool_dispatcher.editor_reader_admission(receipts.workspace) if editor_guard else None
            editor_patch = self._tool_dispatcher.editor_patch_admission(receipts.workspace) if editor_guard and not planning else None
            program_profile = None if planning or restricted else await self._tool_dispatcher.program_admission(receipts.workspace)
            task_policy = None if planning or restricted else self._tool_dispatcher.recorded_task_policy()
            steering = {}
            attached = self.accepts_attached_prompts
            if (
                (attached or getattr(self._ui, "accepts_owner_steering", False) is True)
                and self._tool_dispatcher.supports_attached_steering()
            ):
                steering["attached_steering" if attached else "owner_steering"] = True
            if callback := getattr(self._ui, "recorded_turn_preparing", None):
                callback(receipts)
            tool_limits = {"tool_limit_synthesis": TOOL_LIMIT_SYNTHESIS_POLICY}
            if max_tool_rounds != DEFAULT_TOOL_ROUNDS:
                tool_limits["max_tool_rounds"] = max_tool_rounds
            if output_limit is not None:
                tool_limits["max_output_tokens"] = output_limit
            if reserve is not None:
                tool_limits["response_token_reserve"] = reserve
            if reasoning_tokens:
                tool_limits["reasoning_tokens"] = reasoning_tokens
            runtime = getattr(self._llmcore, "config", None)
            defaults = runtime.get("llmcore", {}) if callable(getattr(runtime, "get", None)) else {}
            bootstrap = {key: defaults.get(f"default_{key}") for key in ("provider", "model")}
            key_route = self._interactive_key_route(options) if not budget_fields else None
            await receipts.open_interactive(
                observed_dialogue=observed_dialogue,
                submission=submission,
                reference_dirs=self._reference_dirs,
                llmcore_session_id=self.llmcore_session_id,
                provider=self.provider, model=self.model,
                persona=self._active_persona.name if self._active_persona else None,
                display_prompt=display_prompt, prompt=prompt, system_prompt=system_prompt,
                options=options, binding_policy=RECORDED_SQLITE_CONNECTION_BINDING,
                **({"spec_workflow_scope": spec_workflow_scope} if spec_workflow_scope is not None else {}),
                **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
                **response_fields,
                **({"llmcore_bootstrap": bootstrap} if valid_llmcore_bootstrap(bootstrap) else {}),
                **({"interactive_key_route": key_route} if key_route is not None else {}),
                local_skills=GRIMOIRE_SKILLDOC_PROFILE,
                **(numbered_read_guidance_options(protocol) if not planning else {}),
                **(buffered_retry_opening(protocol) if not budget_fields else {}),
                **(stored_response_opening(protocol) if not budget_fields else {}),
                **({"tool_schema_budget": self._tool_dispatcher.tool_schema_budget}
                   if not planning and self._tool_dispatcher.tool_schema_budget else {}),
                **({"tool_schema_eager": sorted(self._tool_dispatcher.tool_schema_eager)}
                   if (not planning and self._tool_dispatcher.tool_schema_budget
                       and self._tool_dispatcher.tool_schema_eager is not None) else {}),
                **({"tool_search_exact_names": True}
                   if (not planning and self._tool_dispatcher.tool_schema_budget
                       and self._tool_dispatcher.tool_search_exact_names) else {}),
                **tool_limits,
                binding=self._recorded_binding(
                    RECORDED_SQLITE_CONNECTION_BINDING, frozen_swarm_preset=frozen_swarm_preset,
                    frozen_council_preset=frozen_council_preset,
                    frozen_worker_tools=frozen_worker_tools, frozen_darwin_workers=frozen_darwin_workers,
                    frozen_nested_worker_guidance=frozen_nested_worker_guidance,
                    frozen_nested_read_policy=frozen_nested_read_policy,
                    frozen_context_retry_limit=bool(compaction and compaction.get("reactive")),
                    frozen_interactive_compaction=bool(rolling), offload_shell_feedback=offload,
                    frozen_recent_source_policy=not planning,
                    offload_file_feedback=file_offload, frozen_dialogue_policy="prior_dialogue" in instruction_options,
                    frozen_dialogue_lookup="dialogue_lookup" in instruction_options,
                    frozen_argument_repair=bool(argument_options),
                    frozen_saved_text_catalog="saved_text_requires_selector" in context_options,
                    **tool_limits,
                ),
                archive_history_digest=history.pop("archive_digest"), history=history,
                **steering,
                **questions,
                **({"editor_buffer_guard": True} if editor_guard else {}),
                **({"editor_reader": editor_reader} if editor_reader else {}),
                **({"editor_patch": editor_patch} if editor_patch else {}),
                **({"editor_edit_handoff": EDITOR_HANDOFF_VERSION}
                   if editor_handoff else {}),
                **({"compaction": compaction} if compaction else {}),
                **({"interactive_compaction": rolling} if rolling else {}),
                **context_options,
                **argument_options,
                **instruction_options,
                **budget_fields,
                **({"swarm_scope": swarm_scope} if swarm_scope else {}),
                **({"private_council_scope": private_council_scope} if private_council_scope else {}),
                **({"frozen_council_preset": True} if frozen_council_preset else {}),
                **({"program_profile": program_profile} if program_profile else {}),
                **({"managed_source_binding": self._recorded_binding(
                    RECORDED_SQLITE_CONNECTION_BINDING, managed_source=True, frozen_swarm_preset=frozen_swarm_preset,
                    frozen_council_preset=frozen_council_preset,
                    frozen_worker_tools=frozen_worker_tools, frozen_darwin_workers=frozen_darwin_workers,
                    frozen_nested_worker_guidance=frozen_nested_worker_guidance,
                    frozen_nested_read_policy=frozen_nested_read_policy,
                    frozen_interactive_compaction=bool(rolling), offload_shell_feedback=offload,
                    frozen_recent_source_policy=not planning,
                    offload_file_feedback=file_offload, frozen_dialogue_policy="prior_dialogue" in instruction_options,
                    frozen_dialogue_lookup="dialogue_lookup" in instruction_options,
                    frozen_argument_repair=bool(argument_options),
                    frozen_saved_text_catalog="saved_text_requires_selector" in context_options,
                    **tool_limits,
                )}
                   if not planning and self._tool_dispatcher.supports_managed_source() else {}),
                **({"plan_policy": planning} if planning else {}),
                **({"accepted_plan": accepted} if accepted else {}),
                **({"task_policy": task_policy} if task_policy else {}),
                **({"memory_recall": observation} if observation is not None else {}),
            )
            if staged_images:
                self.release_staged_images(staged_images)
            self._last_memory_recall = observation
            if submission is not None:
                from wairu.sessions.background_questions import (
                    BackgroundFollowup,
                    background_answer_text,
                )

                self._persona_overlay_pending = False
                background = isinstance(submission, BackgroundFollowup)
                shown = background_answer_text(display_prompt) if background else display_prompt
                self._record_turn("user", shown, kind="background_answer" if background else None)
                if self._ui is not None:
                    self._ui.attached_prompt(shown)
            self._recorded_pool = receipts.pool
            self._recorded_notice(f"Recorded coding turn {receipts.id}")
            if participant_guidance is not None:
                names = ", ".join(f"@{row['alias']}" for row in participant_guidance["replies"])
                label = f"Participant advice from {names}" if names else "Live participant advice enabled"
                if "sources" in participant_guidance:
                    label += " · recorded sources attached"
                elif participant_guidance.get("live", {}).get("with_sources"):
                    label += " · recorded sources enabled"
                access = (f"reviewed patches to {len(paths)} selected files only"
                          if (paths := participant_guidance.get("patch_paths")) else "read-only workspace review")
                self._recorded_notice(f"{label} · {access}")
            tracked, self._tracked_context = self._tracked_context, None
            if tracked is not None and not tracked.matches(
                (receipts.workspace, self.session_id, self.llmcore_session_id),
                receipts.opened.get("archive_history_digest"), display_prompt,
            ):
                self._notice_trace("Tracked draft cleared because the prompt or conversation changed.")
                tracked = None
            recorder = await capture.enter_async_context(self._capture_recorded_turn(
                receipts, **({"draft_context": tracked} if tracked is not None else {}),
            ))
            return await self._drive_recorded_turn(receipts, recorder, spending=spending)

    def _interactive_key_route(self, options: dict) -> dict[str, str] | None:
        """Pin the destination of a credential-file compatible direct request."""
        from wairu.credentials import CredentialError, launch_key_destination
        from wairu.repl.model_catalog import provider_config_scope

        provider, model = options.get("provider"), options.get("model")
        if options.get("manual_route") is not True or not provider or not model:
            return None
        if (provider, model) != (self.provider, self.model):
            return None
        if not (scope := provider_config_scope(self._llmcore, provider)):
            return None
        try:
            destination = launch_key_destination(self._llmcore.config, provider)
        except CredentialError:
            return None
        return {"provider": provider, "scope": scope, "destination": destination}

    @asynccontextmanager
    async def _capture_recorded_turn(self, receipts: CodingReceipts, *, draft_context=None):
        mode = self._interactive_trace_mode()
        if (mode == "off" and draft_context is None) or (receipts.closed is not None and mode != "launch"):
            yield None
            return
        from wairu.sessions.trace_capture import capture_recorded_turn

        launch = mode == "launch"
        directory = self._trace_dir
        if directory is None:
            from wairu.sessions.trace_capture import local_capture_directory

            try:
                directory = await asyncio.to_thread(local_capture_directory, receipts.journal)
            except OSError:
                self._notice_trace("Could not open the private trace directory. The recorded turn will continue.")
                yield None
                return
        async with capture_recorded_turn(
            receipts, directory, context=draft_context is not None or (self._trace_context if launch else mode == "context"),
            http=self._trace_http if launch else mode in ("http", "context"),
            http_bodies=self._trace_http_bodies if launch else None, notice=self._notice_trace,
            opened=getattr(self._ui, "recorded_trace_opened", None),
            draft_context=draft_context,
        ) as recorder:
            yield recorder

    def _interactive_trace_mode(self) -> str:
        if self._trace_capture_override is not None:
            return self._trace_capture_override
        if self._trace_dir is not None:
            return "launch"
        profile = self._wairu_config_section("interactive").get("trace_capture")
        return profile if profile in ("metadata", "http", "context") else "off"

    @property
    def quit_reply_grace_seconds(self) -> float:
        seconds = self._wairu_config_section("interactive").get("quit_reply_grace_seconds", 2.0)
        return float(seconds) if type(seconds) in (int, float) and 0 <= seconds <= threading.TIMEOUT_MAX else 2.0

    def trace_capture_status(self) -> str:
        """Describe capture for the next turn in this terminal."""
        if not self._trace_capture_supported():
            return "Unavailable · requires recorded Lite, recorded Auto or Darwin"
        mode = self._interactive_trace_mode()
        if mode == "launch":
            details = ["Provider metadata"]
            if self._trace_context:
                details.append("prepared-context evidence")
            if self._trace_http or self._trace_http_bodies is not None:
                details.append("HTTP timings")
            if self._trace_http_bodies is not None:
                details.append(f"private HTTP bodies ({self._trace_http_bodies} min)")
            return " · ".join([", ".join(details), "launch flags"])
        label = {"metadata": "Provider metadata", "http": "Provider metadata and HTTP timings",
                 "context": "Prepared context and HTTP timings", "off": "Off"}[mode]
        if mode != "off" and self._trace_capture_override is None:
            return f"{label} · profile"
        return label

    def set_trace_capture(self, mode: str) -> None:
        if mode in ("metadata", "http", "context") and not self._trace_capture_supported():
            raise ValueError("Trace capture requires recorded Lite, recorded Auto or Darwin.")
        self._trace_capture_override = None if mode == "default" else mode
        if mode == "off":
            self._tracked_context = None

    def _trace_capture_supported(self) -> bool:
        return self.recorded_auto or self.active_engine == ("lite" if self._record_coding_turns else "darwin")

    async def _open_darwin_trace(self, *, turn_id=None) -> "TraceRecorder | None":
        mode = self._interactive_trace_mode()
        if mode == "off":
            return None
        from wairu.sessions.trace import TraceRecorder
        from wairu.sessions.trace_capture import local_capture_directory, prepare_capture_directory
        from wairu.sessions.trace_catalog import RecordedTrace
        from wairu.sessions.trace_follow import TraceBinding

        try:
            directory = self._trace_dir
            if directory is None:
                directory = await asyncio.to_thread(lambda: local_capture_directory(default_journal()))
            else:
                directory = await asyncio.to_thread(prepare_capture_directory, directory)
            path = directory / f"darwin-{uuid.uuid4().hex}.jsonl"
            launch = mode == "launch"
            recorder = TraceRecorder(
                path, agent_turn=True, provider_attempts=True, darwin_timeline=True,
                turn_id=turn_id,
                trace_context=self._trace_context if launch else mode == "context",
                trace_http=self._trace_http if launch else mode in ("http", "context"),
                trace_http_bodies=self._trace_http_bodies if launch else None,
            )
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            self._notice_trace(f"Could not open the private Darwin trace ({type(exc).__name__}).")
            return None
        run, device, inode = recorder.capture_identity()
        self.latest_darwin_trace = RecordedTrace(
            path, TraceBinding(run, turn_id, device, inode), datetime.now(timezone.utc).isoformat(),
        )
        self._notice_trace(f"Private trace {shlex.quote(str(path))}")
        return recorder

    def _notice_trace(self, message: str) -> None:
        self._recorded_notice(escape(message))

    async def _drive_recorded_turn(
        self, receipts: CodingReceipts, recorder: "TraceRecorder | None" = None, *,
        spending=None, swarm_retry=None, resume_scope=None,
    ) -> str:
        from wairu.sessions.turn_cancellation import run_cancellable

        if callback := getattr(self._ui, "recorded_turn_started", None):
            await callback(receipts)
        async with self._classic_recorded_interrupts(receipts):
            request, response = await run_cancellable(
                receipts, lambda: self._execute_recorded_turn(
                    receipts, recorder, spending=spending, swarm_retry=swarm_retry, resume_scope=resume_scope,
                ),
            )
            if request is not None:
                if receipts.saved_answer_only:
                    raise SavedAnswerNeedsReview
                await self._finish_recorded_cancel(receipts, request)
            elif receipts.closed:
                await self._record_tool_text(receipts)
                if receipts.steering_steps:
                    await self._record_delivered_steering(receipts)
        return response

    @asynccontextmanager
    async def _classic_recorded_interrupts(self, receipts):
        if not self.can_edit_terminal_draft or threading.current_thread() is not threading.main_thread():
            yield
            return

        from wairu.sessions.turn_cancellation import describe_cancellation, queue_cancel

        loop = asyncio.get_running_loop()
        command_id = uuid.uuid4().hex
        pending = None
        active = True

        async def save_stop():
            try:
                result = await asyncio.to_thread(
                    queue_cancel, receipts.journal, receipts.workspace, receipts.id, command_id, None, pause_queue=True,
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                self._recorded_notice(f"Could not stop this recorded turn. {escape(str(exc))}")
                return False
            self._recorded_notice(describe_cancellation(result))
            return True

        def request_stop():
            nonlocal pending
            if active and (pending is None or (pending.done() and not pending.result())):
                pending = loop.create_task(save_stop())
            return pending

        previous = signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(request_stop))
        self._classic_turn_stop = request_stop
        try:
            yield
        finally:
            active = False
            self._classic_turn_stop = None
            signal.signal(signal.SIGINT, previous)
            if pending is not None:
                await asyncio.shield(pending)

    async def _prompt_turn_input(self, label):
        stop = self._classic_turn_stop
        options = {"handle_sigint": False} if stop is not None else {}
        try:
            return await self._prompt_session.prompt_async(label, **options)
        except KeyboardInterrupt:
            if stop is not None and (pending := stop()) is not None:
                await asyncio.shield(pending)
            raise

    async def _record_tool_text(self, receipts: CodingReceipts) -> None:
        from wairu.repl.transcript import tool_text_row
        from wairu.sessions.transcript_tool_text import settled_tool_texts

        if not any(step.get("stream_finish_reason") == "tool_calls" and step["calls"] for step in receipts.steps.values()):
            return

        def read():
            with receipts.journal.transaction() as db:
                return settled_tool_texts(db, receipts.workspace, [receipts.id]).get(receipts.id, ())

        try:
            messages = await asyncio.to_thread(read)
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Could not load settled tool text for %s: %s", receipts.id, exc)
            return
        known = {row["sequence"] for row in self._transcript
                 if row.get("turn_id") == receipts.id and row.get("kind") == "tool_text"}
        self._transcript.extend(tool_text_row(row, receipts.id) for row in messages if row["seq"] not in known)

    async def _record_delivered_steering(
        self, receipts: CodingReceipts | JournalWriter, *, darwin=False, before_seq=None,
    ) -> None:
        from wairu.repl.transcript import steering_row
        from wairu.sessions.turn_steering import delivered_steering

        def read():
            with receipts.journal.transaction() as db:
                if darwin:
                    from wairu.sessions.darwin_steering import delivered_darwin_steering

                    return delivered_darwin_steering(db, receipts.workspace, receipts.id, before_seq=before_seq)
                return delivered_steering(db, receipts.workspace, [receipts.id], before_seq=before_seq).get(receipts.id, ())

        try:
            messages = await asyncio.to_thread(read)
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Could not load delivered steering for %s: %s", receipts.id, exc)
            return
        known = {row["command_id"] for row in self._transcript
                 if row.get("turn_id") == receipts.id and row.get("kind") == "steering"}
        for message in messages:
            if message["command_id"] in known:
                continue
            row = steering_row(message, receipts.id)
            self._transcript.append(row)
            if callback := getattr(self._ui, "recorded_steering", None):
                callback(row)
            elif self._ui is None:
                self._recorded_notice(f"Steer · {escape(row['content'])}")

    async def _finish_recorded_cancel(self, receipts, request):
        from wairu.sessions.coding_archive import complete_archive
        from wairu.sessions.turn_cancellation import record_cancellation

        # Cancellation may have landed during a shielded journal append or
        # just after an approval from another connection. Reload under the
        # existing lease after the worker and its child processes unwind.
        await record_cancellation(receipts, request)
        if receipts.closed or receipts.archived:
            return
        if (show_cancelled := getattr(self._ui, "recorded_turn_cancelled", None)) is not None:
            show_cancelled()
        reviewed = receipts.archive_request["reviewed_at"] if receipts.archive_request else receipts.tail
        await complete_archive(receipts, reviewed, self._llmcore)
        if receipts.steering_steps:
            await self._record_delivered_steering(receipts, before_seq=receipts.tail)
        self._recorded_notice("Turn cancelled and archived. The conversation is ready for another prompt.")

    async def _execute_recorded_turn(
        self, receipts: CodingReceipts, recorder: "TraceRecorder | None" = None, *,
        spending=None, swarm_retry=None, resume_scope=None,
    ) -> str:
        from wairu.credentials import missing_recorded_provider_credential
        from wairu.sessions.participant_inbox import ParticipantInputAdvanced
        from wairu.sessions.recorded_provider import observe_request_activity
        from wairu.sessions.turn_recovery import recorded_startup_provider, recorded_turn_route
        from wairu.sessions.turn_steering import SteeringAdvanced

        opened = receipts.opened
        if spending is None and swarm_retry is None:
            try:
                answer = await self._recover_local_recorded_answer(receipts, recorder)
            except (SteeringAdvanced, ParticipantInputAdvanced):
                if receipts.saved_answer_only:
                    raise SavedAnswerNeedsReview from None
            else:
                if answer is not None:
                    return answer
        requirement = await asyncio.to_thread(
            missing_recorded_provider_credential, self, recorded_turn_route(receipts).get("provider"),
            recorded_startup_provider(receipts),
        )
        if requirement is None and self._llmcore is None and receipts.pool:
            from wairu.repl.recovery import missing_terminal_answer_credential

            requirement = await missing_terminal_answer_credential(self, turn=receipts)
        if requirement:
            raise UnsettledTurn(
                "provider_credentials_required",
                f"API key required for {requirement['provider']}. Use /auth or /recovery pick.",
            )
        dispatcher = self._tool_dispatcher
        if dispatcher is None:
            raise UnsettledTurn("runtime_unavailable", "The recorded Lite runtime is unavailable. Check its profile and provider settings.")
        if dispatcher.session_id != opened["llmcore_session_id"]:
            raise UnsettledTurn("session_changed", "The admitted llmcore session is unavailable")
        swarm_recovery = None
        if resume_scope is not None and (scope := opened.get("swarm_scope")):
            if self._swarm is None:
                raise UnsettledTurn("contract_changed", "The recorded swarm dispatcher is unavailable")
            if self._swarm.recorded_scope() != scope:
                recovery = await asyncio.to_thread(self._swarm.copy_for_recorded_scope, scope)
                swarm_recovery = (self._swarm, recovery)
                self._recovering_swarm = recovery
                resume_scope.push_async_callback(recovery.stop_peer_wakes)
                resume_scope.callback(setattr, self, "_recovering_swarm", None)
        await self._validate_recorded_turn(receipts, self._llmcore)
        if receipts.pool:
            if spending is None:
                spending = await bind_coding_pool(self._llmcore, receipts)
        elif receipts.budget_id:
            options = opened["options"]
            if spending is None:
                from wairu.sessions.swarm_routes import split_worker_route

                _, _, effort = split_worker_route(opened["budget_route"]["grant"])
                spending = await bind_coding_spend(
                    self._llmcore, receipts, receipts.budget_id,
                    provider=options.get("provider") or self.provider, model=options.get("model") or self.model,
                    effort=effort, reactive=receipts.reactive_context,
                )
            if spending[1].record() != opened["budget_route"]:
                raise UnsettledTurn("contract_changed", "The configured budgeted route changed")
        if spending is not None:
            schedule = await guarded_turn_schedule(self._llmcore, receipts, spending[1])
            capacity = dispatcher.recorded_spending(*spending, schedule=schedule)
        else:
            schedule = await recorded_capacity_schedule(self._llmcore, receipts)
            capacity = dispatcher.recorded_capacity(schedule) if schedule is not None else nullcontext()
        observe = getattr(self._ui, "recorded_model_activity", None)
        with (
            dispatcher.capture(recorder) if recorder else nullcontext(),
            capacity,
            observe_request_activity(observe) if observe else nullcontext(),
        ):
            response_options = {
                "response_schema": receipts.response_schema,
                "response_repair_instruction": opened["response_repair_instruction"],
            } if receipts.response_schema is not None else {}
            while True:
                turn = await dispatcher.run_turn(
                    opened["prompt"], opened["system_prompt"], receipts=receipts, **opened["options"],
                    **response_options,
                    **({"swarm_recovery": swarm_recovery} if swarm_recovery else {}),
                    **({"swarm_retry": swarm_retry} if swarm_retry else {}),
                    **({"question_prompt": self._prompt_recorded_question} if receipts.interactive_questions else {}),
                )
                if receipts.context_retry:
                    from wairu.sessions.reactive_compaction import publish_recovered_handoff

                    await publish_recovered_handoff(self._llmcore, receipts)
                try:
                    return await self._publish_recorded_reply(receipts, turn)
                except (SteeringAdvanced, ParticipantInputAdvanced) as exc:
                    if receipts.saved_answer_only:
                        raise SavedAnswerNeedsReview from exc
                    if receipts.exit_after_reply:
                        return ""
                    continue

    async def _recover_local_recorded_answer(self, receipts: CodingReceipts, recorder):
        from wairu.sessions.coding_archive import session_store_client
        from wairu.sessions.recorded_answer import (
            has_recoverable_answer_draft, recorded_answer_attempt, recover_recorded_answer,
        )

        if not receipts.budget_id or self._wairu_config_section("moderation").get("enabled"):
            return None
        attempt = recorded_answer_attempt(receipts)
        if attempt is None:
            return None
        retained = await asyncio.to_thread(has_recoverable_answer_draft, receipts)
        if not (retained or self._llmcore is None or receipts.saved_answer_only):
            return None
        if receipts.opened["llmcore_session_id"] != self.llmcore_session_id:
            raise UnsettledTurn("session_changed", "The admitted llmcore session is unavailable")

        if self._llmcore is not None:
            store = nullcontext(self._llmcore)
        else:
            from llmcore.api import LLMCore

            if not (getattr(LLMCore, "supports_optional_default_provider", False)
                    and getattr(LLMCore, "supports_scoped_provider_startup", False)):
                return None
            store = session_store_client(
                self.config_path, route=receipts.opened.get("llmcore_bootstrap"), session_keys=self._session_provider_keys,
            )
        async with store as client:
            await self._validate_recorded_turn(receipts, client, check_tokenizer=False)
            if receipts.pool and contract_digest({"routing": client.config.get("routing", {})}) != receipts.pool.policy:
                raise UnsettledTurn("contract_changed", "The guarded pool routing policy changed")
            was_settled = attempt["step"] in receipts.steps
            recovered = await recover_recorded_answer(
                client, receipts, attempt, self.llmcore_session_id, retained_reply=retained,
            )
            if recovered is None:
                if receipts.saved_answer_only:
                    raise SavedAnswerNeedsReview
                return None
            if recorder and not was_settled:
                recorder.receipt("attempt.reconciled", receipts.step_sequences[attempt["step"]])
            if receipts.context_retry:
                from wairu.sessions.reactive_compaction import publish_recovered_handoff

                await publish_recovered_handoff(client, receipts)
            turn, check_charge = recovered
            return await self._publish_recorded_reply(receipts, turn, check_charge=check_charge, automatic_title=False)

    async def _validate_recorded_turn(self, receipts: CodingReceipts, client, *, check_tokenizer=True):
        opened = receipts.opened
        await self._refresh_reference_dirs()
        frozen_swarm_preset = bool(opened.get("swarm_scope", {}).get("worker_preset"))
        binding_options = {"frozen_swarm_preset": frozen_swarm_preset,
                           "frozen_council_preset": opened.get("frozen_council_preset", False),
                           "frozen_worker_tools": bool(opened.get("swarm_scope", {}).get("worker_tool_schema")),
                           "frozen_nested_worker_guidance": "nested_worker_system" in opened.get("swarm_scope", {}),
                           "frozen_nested_read_policy": "nested_read_policy" in opened.get("swarm_scope", {}),
                           "frozen_darwin_workers": bool(opened.get("swarm_scope", {}).get("darwin_worker_policy")),
                           "frozen_context_retry_limit": receipts.reactive_context,
                           "frozen_interactive_compaction": bool(opened.get("interactive_compaction")),
                           "frozen_recent_source_policy": "retire_recent_sources" in opened,
                           "frozen_dialogue_policy": "prior_dialogue" in opened,
                           "frozen_dialogue_lookup": "dialogue_lookup" in opened,
                           "frozen_argument_repair": "native_argument_repair_hint" in opened,
                           "frozen_saved_text_catalog": "saved_text_requires_selector" in opened,
                           "max_tool_rounds": opened.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS),
                           "max_output_tokens": opened.get("max_output_tokens"),
                           "response_token_reserve": opened.get("response_token_reserve"),
                           "reasoning_tokens": opened.get("reasoning_tokens", 0),
                           "tool_limit_synthesis": opened.get("tool_limit_synthesis"),
                           "offload_shell_feedback": opened.get("offload_shell_feedback"),
                           "offload_file_feedback": opened.get("offload_file_feedback", False)}
        # Receipt format identifies which project context contributed to the
        # binding. Launcher defaults can change between admission and resume.
        if "workspace_instructions" in opened:
            binding_options["project_context"] = ProjectContextSnapshot()
        elif self._scoped_recorded_instructions():
            binding_options["project_context"] = await asyncio.to_thread(
                capture_project_context, config=self._wairu_config_section("project"),
            )
        if not self._matches_recorded_binding(
            opened["binding"], opened.get("binding_policy"), **binding_options,
        ):
            # A reviewed Git snapshot travels with the job. Recent Git history
            # is advisory once that immutable source has an explicit approval.
            source_approved = any(
                decision["approved"] is True and decision.get("managed_job", {}).get("source")
                for decision in receipts.approvals.values()
            )
            if not source_approved or not self._matches_recorded_binding(
                opened.get("managed_source_binding"), opened.get("binding_policy"), managed_source=True, **binding_options,
            ):
                from wairu.sessions.provider_replay import differing_replay_config, replay_change_labels

                detail = "Resume with the original configuration, route and persona"
                changes = ()
                if receipts.pending_provider_retry and (attempt := receipts.provider_attempt):
                    changes = differing_replay_config(attempt.get("replay_parts"), client.config)
                    if labels := replay_change_labels(changes):
                        detail += f". The authorized resend differs in {labels}."
                raise UnsettledTurn("contract_changed", detail, replay_changes=changes)
        if check_tokenizer and (destination := (opened.get("interactive_compaction") or {}).get("tokenizer_destination")):
            from wairu.sessions.headless_compaction import interactive_tokenizer_destination

            if interactive_tokenizer_destination(client, opened["options"]) != destination:
                raise UnsettledTurn("contract_changed", "The recorded serving tokenizer destination changed")
        if instructions := opened.get("workspace_instructions"):
            from wairu.workspace_instructions import instruction_scope

            root, chain = await asyncio.to_thread(instruction_scope, Path.cwd())
            if (str(root), chain[-1].relative_to(root).as_posix()) != (instructions["root"], instructions["scope"]):
                raise UnsettledTurn("instruction_scope_changed", "The admitted workspace instruction scope changed")
        receipts.check_pending(allow_saved_completion=True)

    async def _publish_recorded_reply(self, receipts: CodingReceipts, turn, *, check_charge=None, automatic_title=True):
        from wairu.sessions.followups import pause_followups
        from wairu.sessions.participant_inbox import require_participant_input_drained
        from wairu.sessions.turn_steering import require_steering_drained

        participant_live = bool(receipts.opened.get("participant_guidance", {}).get("live"))
        if receipts.response_schema and turn.structured_output is None:
            raise ValueError("The structured turn produced no validated outcome")
        answer = turn.structured_output or {"response": clean_assistant_text(turn.response_text)}
        check_completion = await required_check_completion(receipts)
        check = check_completion.get("required_check")
        verification = receipts.opened.get("spec_workflow_scope", {}).get("verification_item")
        spec = await asyncio.to_thread(observe_spec_completion, receipts, check) if check and verification else None
        edit_completion = (await asyncio.to_thread(required_edit_completion, receipts)
                           if "required_edit_paths" in receipts.opened else {})
        incomplete = (turn.tool_stop or turn.output_truncated or required_check_failed(check)
                      or edit_completion.get("required_edits", {}).get("status") == "missing"
                      or spec_completion_failed(spec))

        def close_turn(db):
            if check_charge is not None:
                check_charge(db)
            if receipts.steering_enabled:
                require_steering_drained(db, receipts)
            if participant_live:
                require_participant_input_drained(db, receipts)
            if incomplete:
                pause_followups(db, receipts.workspace, receipts.parent)

        receipts.sealing_reply = True
        try:
            await receipts.add(
                "turn.closed", "", turn_id=receipts.id, session_id=self.llmcore_session_id, **answer,
                **({"budget_id": receipts.budget_id} if receipts.budget_id else {}),
                **check_completion,
                **edit_completion,
                **({"spec_verification": spec} if spec is not None else {}),
                **receipts.question_markers,
                **({"tool_stop": turn.tool_stop} if turn.tool_stop else {}),
                **({"tool_round_limit_reached": turn.tool_round_limit_reached} if turn.tool_round_limit_reached else {}),
                **({"output_truncated": True} if turn.output_truncated else {}),
                **({"truncated_tool_stream": True} if receipts.truncated_tool_stream else {}),
                before_insert=close_turn if check_charge or receipts.steering_enabled or participant_live or incomplete else None,
            )
        finally:
            receipts.sealing_reply = False
        for notice in recorded_reply_notices({**receipts.closed, **receipts.checkpoint_status_fields()}):
            self._recorded_notice(notice)
        if receipts.planning and (await self._session_plan()).get("turn") == receipts.id:
            self._recorded_notice("Plan ready for review. Use /plan show to inspect the exact revision.")
        display_answer = self._recorded_display_answer(receipts.closed)
        if automatic_title and display_answer and not isinstance(display_answer, _UnavailableReply):
            self._start_automatic_title(receipts)
        return display_answer

    def _start_automatic_title(self, receipts: CodingReceipts) -> None:
        if self._title_task is not None:
            return
        config = self._wairu_config_section("session_titles")
        if config.get("enabled") is not True:
            return
        route, budget = config.get("route"), config.get("budget")
        if not isinstance(route, str) or not route or not isinstance(budget, str) or not budget or budget == receipts.budget_id:
            return
        from wairu.repl.automatic_title import generate_session_title

        self._title_task = asyncio.create_task(generate_session_title(
            self._llmcore, receipts.journal, receipts.workspace, receipts.parent, receipts.id, route=route, budget=budget,
        ))

    @staticmethod
    def _recorded_display_answer(closing):
        if reason := closing.get("response_validation", {}).get("reason"):
            return _UnavailableReply(response_failure_text(reason))
        response = closing["response"]
        if (closing.get("tool_stop") or closing.get("output_truncated") or required_check_failed(closing.get("required_check"))
                or closing.get("required_edits", {}).get("status") == "missing"
                or spec_completion_failed(closing.get("spec_verification"))):
            return _UnavailableReply(response)
        return response

    @property
    def browses_recorded_conversations(self) -> bool:
        return self._lite_recording or self.darwin_recording_enabled

    @property
    def has_turn_to_resume(self) -> bool:
        return self._resume_coding_turn is not None or self._resume_darwin_turn is not None

    async def resume_recorded_turn(self) -> bool:
        receipts, self._resume_coding_turn = self._resume_coding_turn, None
        grant, self._resume_swarm_grant = self._resume_swarm_grant, None
        if receipts is not None:
            resumed = await self._resume_recorded_turn(receipts)
            if grant is not None:
                await self._restore_resumed_swarm_grant(grant)
            return resumed
        recording, self._resume_darwin_turn = self._resume_darwin_turn, None
        if recording is None:
            return False

        from wairu.repl.darwin_recovery import resume_recorded_darwin

        previous_attempt = self._provider_attempts.latest
        try:
            response = await resume_recorded_darwin(self, recording)
        except UnsettledTurn as exc:
            await self._recorded_error(exc, attempt=self._provider_attempts.since(previous_attempt))
        except ValueError as exc:
            self._recorded_notice(str(exc))
        except Exception as exc:
            detail = provider_failure(exc, self._provider_attempts.since(previous_attempt), self.provider)
            if detail is None:
                raise
            await self._report_provider_failure(detail)
        else:
            return self.present_darwin_recovery_reply(response, structured=recording.response_contract is not None)
        return False

    async def _restore_resumed_swarm_grant(self, grant: "TerminalSwarmGrant") -> None:
        from llmcore.exceptions import ConfigError

        if self._swarm is None:
            self._recorded_notice("The active Swarm grant could not be kept. The Swarm dispatcher is unavailable.")
            return
        try:
            await asyncio.to_thread(self._swarm.restore_terminal_grant, grant)
        except (ConfigError, ValueError, OSError, sqlite3.Error) as exc:
            self._swarm.set_enabled(False)
            self._recorded_notice(f"The active Swarm grant could not be kept. {exc}")
        else:
            self._swarm.start_peer_wakes()
            self._recorded_notice("Swarm grant kept for future turns.")

    def present_darwin_recovery_reply(self, response: str, *, structured: bool = False) -> bool:
        if response:
            self._record_turn("assistant", response)
            if self._ui is not None:
                self._ui.assistant_message(response)
            else:
                display_assistant_message(response, literal=structured)
        self._show_usage_footer()
        return not isinstance(response, _UnavailableReply)

    async def accept_swarm_retry(self, request_id: str) -> dict:
        from wairu.sessions.swarm_retry import read_retry

        if self._swarm is None:
            raise ValueError("The swarm dispatcher is unavailable")
        journal = default_journal()
        workspace = str(Path.cwd().resolve())
        request = await asyncio.to_thread(read_retry, journal, workspace, self.llmcore_session_id, request_id)
        if not (turn_id := request.get("coding_turn")):
            return await self._swarm.accept_retry(request_id)
        if request["state"] == "queued":
            await self.recover_recorded_swarm(
                request["batch"], expected_turn=turn_id, generation=request["generation"],
                members=request["members"], retry_unknown=request["retry_unknown"], retry_request=request,
            )
            request = await asyncio.to_thread(read_retry, journal, workspace, self.llmcore_session_id, request_id)
        return {"ok": request["state"] == "admitted", "request": request}

    async def recover_recorded_swarm(self, batch: str, *, expected_turn=None, **options: Any) -> None:
        turn = await self._pending_recorded_turn() if self._record_coding_turns else None
        if turn is None:
            raise ValueError("Reopen the pending recorded turn with wairu run --resume-turn TURN_ID")
        if expected_turn is not None and expected_turn != turn:
            raise ValueError("Retry belongs to a different recorded coding turn")
        receipts = CodingReceipts(default_journal(), str(Path.cwd().resolve()), turn, parent=self.session_id)
        await self._resume_recorded_turn(receipts, swarm_retry=(batch, options))

    def _recorded_darwin_swarm(self) -> bool:
        return self.active_engine == "darwin" and (
            self.guarded_darwin or self._wairu_config_section("darwin").get("repl_record_turns", self._lite_recording) is True
        )

    def _swarm_needs_lite(self) -> bool:
        swarm = self._swarm
        return bool(swarm is not None and swarm.enabled and (swarm.allow_fork or swarm.task_board))

    async def _resume_recorded_turn(self, receipts: CodingReceipts, *, swarm_retry=None) -> bool:
        previous_attempt = self._provider_attempts.latest
        try:
            action = "Recovering saved answer for" if receipts.saved_answer_only else "Reopening recorded turn"
            self._recorded_notice(f"{action} {receipts.id}")
            keep_wal = keep_coding_journal_open_from_config(self._wairu_config_section("protocol")) and not (
                receipts.closed or receipts.archived or receipts.saved_answer_only
            )
            async with AsyncExitStack() as capture, receipts.coordinate_interactive(keep_wal=keep_wal):
                capture.enter_context(self.use_recorded_engine("lite"))
                if callback := getattr(self._ui, "recorded_turn_preparing", None):
                    callback(receipts)
                await asyncio.to_thread(receipts.load)
                self._last_memory_recall = receipts.opened.get("memory_recall")
                self._recorded_pool = receipts.pool
                if receipts.archived:
                    unknown = receipts.archived["unconfirmed"]
                    count = (unknown["model_step"] is not None) + len(unknown["effects"]) + unknown["session_hook"]
                    self._recorded_notice(
                        f"Turn {receipts.id} was archived with {count} unconfirmed operations. "
                        f"Inspect its effects with wairu turn show {receipts.id}."
                    )
                    return False
                if receipts.archive_request and not receipts.cancelled:
                    self._recorded_notice(
                        f"Archive pending. Retry wairu turn archive {receipts.id} "
                        f"--session {shlex.quote(receipts.parent)} "
                        f"--at {receipts.archive_request['reviewed_at']}."
                    )
                    return False
                if swarm_retry:
                    from wairu.sessions.swarm_parent import coding_swarm_effects

                    batch, options = swarm_retry
                    matches = [effect for effect in coding_swarm_effects(receipts, pending=True) if effect["batch"] == batch]
                    if (not receipts.blocked or receipts.blocked["state"] != "swarm_pending" or len(matches) != 1
                        or not (type(options.get("generation")) is int and options["generation"] > 0)):
                        raise ValueError("Choose the batch and generation from the inspected pending swarm")
                recorder = await capture.enter_async_context(self._capture_recorded_turn(receipts))
                if receipts.closed is not None:
                    if recorder:
                        recorder.receipt("turn.replayed", receipts.tail)
                    for notice in recorded_reply_notices({**receipts.closed, **receipts.checkpoint_status_fields()}):
                        self._recorded_notice(notice)
                    response = self._recorded_display_answer(receipts.closed)
                    if receipts.steering_steps:
                        await self._record_delivered_steering(receipts)
                else:
                    response = await self._drive_recorded_turn(
                        receipts, recorder, swarm_retry=swarm_retry, resume_scope=capture,
                    )
            if response:
                self._record_turn("assistant", response)
                if self._ui is not None:
                    self._ui.assistant_message(response)
                elif receipts.response_schema is not None:
                    display_assistant_message(response, literal=True)
                else:
                    display_assistant_message(response)
            self._show_usage_footer()
            return not isinstance(response, _UnavailableReply)
        except SavedAnswerNeedsReview:
            self._recorded_notice("Turn is pending. Use /recovery to review what's needed next.")
        except UnsettledTurn as exc:
            await self._recorded_error(exc, attempt=self._provider_attempts.since(previous_attempt))
        except ValueError as exc:
            self._recorded_notice(str(exc))
        except Exception as exc:
            detail = provider_failure(exc, self._provider_attempts.since(previous_attempt), self.provider)
            if detail is None:
                raise
            await self._report_provider_failure(detail)
        return False

    async def _run_cognitive_cycle(
        self, user_message: str, route: Optional[Any] = None, *, submission=None, selected_skill=None, swarm_task=False,
        draft_images=None, listed_effort: bool | None = None, model_prompt: str | None = None,
        spec_workflow_scope: dict | None = None, participant_guidance: dict | None = None,
        darwin_findings: dict | None = None,
    ) -> str:
        """
        Run one iteration of the cognitive cycle.

        Uses LLMCore.chat() for actual LLM interaction when available,
        or falls back to simple pattern matching for development/testing.

        Args:
            user_message: The user's message for this turn.
            route: Optional F5 :class:`~wairu.router.RouteDecision` — when
                set, THIS turn runs on the routed (provider, model) instead
                of the session defaults.
            model_prompt: Prompt with prepared attachments for the model. User-facing
                history retains ``user_message``.
        """
        from wairu.credentials import released_provider_needs_key
        from wairu.sessions.turn_submissions import TurnSubmission

        darwin_reply = submission if getattr(submission, "engine", None) == "darwin" else None
        darwin_submission = submission if isinstance(submission, TurnSubmission) and self.active_engine == "darwin" else None
        darwin_followup = submission if isinstance(submission, Followup) and self.active_engine == "darwin" else None
        if darwin_reply is None and not self.recorded_pool_name and (released := released_provider_needs_key(
            self._llmcore, route.provider if route is not None else self.provider,
        )):
            return _UnavailableReply(
                f"Provider {released} needs a credential. Use /login {released} or choose another with /provider."
            )
        # F4: COMPLEX turns can route through the streaming Darwin engine
        # ([wairu.darwin] repl_routing, default OFF).  ``None`` means
        # "handle normally" — gate off, turn not complex, or Darwin
        # unavailable during setup.
        task = user_message if model_prompt is None else model_prompt
        self._last_memory_recall = None
        if selected_skill is not None:
            task += (
                "\n\nExplicitly selected skill. Apply its instructions under the task above "
                "and the current tool and approval policy.\n"
                + json.dumps(selected_skill, ensure_ascii=False)
            )
        classic_images = not draft_images and submission is None and self._has_classic_images()
        if classic_images:
            draft_images = self.staged_images
        if darwin_findings is not None and (
            not self.can_admit_response_schema(self.active_engine) or self.active_engine != "darwin"
            or draft_images or submission is not None or self.response_schema is not None
        ):
            return _UnavailableReply("A findings review requires a recorded Darwin terminal text turn.")
        image_darwin = bool(draft_images and self.active_engine == "darwin")
        structured_darwin = self.active_engine == "darwin" and (
            self.response_schema is not None or getattr(darwin_submission, "response_schema", None) is not None
        )
        if structured_darwin and (not (image_darwin or darwin_followup or self.can_admit_response_schema("darwin"))
                                  or spec_workflow_scope is not None):
            return _UnavailableReply("A Darwin response schema requires a recorded turn.")
        if draft_images:
            self._require_draft_image_route(route)
        if image_darwin and any(set(image) != {"data", "media_type"} for image in draft_images):
            return _UnavailableReply("Darwin needs local image bytes. Use /image to attach the original file.")
        if darwin_reply is None and listed_effort is None:
            from wairu.repl.route_picker import check_selected_effort

            listed_effort = await check_selected_effort(self) if route is None else False
        request_guidance = None
        if not self._record_coding_turns and self._llmcore is not None and self._scoped_instructions():
            from wairu.workspace_instructions import capture_workspace_instructions

            try:
                snapshot = await asyncio.to_thread(capture_workspace_instructions, Path.cwd())
            except (OSError, ValueError) as exc:
                return _UnavailableReply(f"Could not prepare workspace guidance. {exc}")
            request_guidance = snapshot["text"] or None
        darwin_response = None
        if not self._record_coding_turns and (not draft_images or image_darwin) and spec_workflow_scope is None:
            with self._one_turn_swarm() if swarm_task and self._recorded_darwin_swarm() else nullcontext():
                darwin_response = await self._maybe_run_darwin_turn(
                    task, route=route, listed_effort=listed_effort, request_guidance=request_guidance,
                    **({"display_prompt": user_message} if task != user_message else {}),
                    **({"inline_images": draft_images} if draft_images else {}),
                    **({"staged_images": draft_images} if classic_images else {}),
                    **({"background_reply": darwin_reply} if darwin_reply else {}),
                    **({"attached_submission": darwin_submission} if darwin_submission else {}),
                    **({"local_followup": darwin_followup} if darwin_followup else {}),
                    **({"darwin_findings": darwin_findings} if darwin_findings is not None else {}),
                    **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
                )
        if darwin_response is not None:
            if structured_darwin or isinstance(darwin_response, _UnavailableReply):
                return darwin_response
            return clean_assistant_text(darwin_response)
        if darwin_reply:
            return _UnavailableReply("Restore the recorded Darwin profile to admit the queued answer.")
        if darwin_submission:
            return _UnavailableReply("Restore a recorded Darwin route to admit the queued prompt.")
        if darwin_followup:
            return _UnavailableReply("Could not admit the queued prompt on Darwin. Check the selected route.")
        if structured_darwin:
            return _UnavailableReply("Could not prepare the recorded Darwin turn with its response schema.")
        if image_darwin:
            return _UnavailableReply("Could not prepare the recorded Darwin image turn. Check the selected vision route.")
        if darwin_findings is not None:
            return _UnavailableReply("Could not prepare the recorded Darwin findings turn.")
        if participant_guidance is not None and not self._record_coding_turns:
            return _UnavailableReply("Could not prepare the recorded Darwin participant review.")
        if self.guarded_darwin:
            return _UnavailableReply("Could not prepare the guarded Darwin turn. Check the configured provider and budget.")
        if getattr(self._ui, "requires_recorded_darwin", False) is True:
            return _UnavailableReply("Could not prepare the recorded Darwin editor turn. Check the configured provider.")
        if not self._record_coding_turns and self.required_check is not None:
            return _UnavailableReply("Required shell verification could not be prepared for this Darwin turn.")
        if self.active_engine == "darwin":
            return _UnavailableReply("Could not start Darwin. Check /status or select another engine.")
        if (not self._record_coding_turns and self._llmcore is not None and submission is None
                and spec_workflow_scope is None and participant_guidance is None):
            from wairu.sessions.darwin_dialogue import lite_dialogue_guidance

            try:
                prior, _ = await self._lite_prior_dialogue(Path.cwd().resolve(), request_guidance, user_message)
                if prior:
                    request_guidance = lite_dialogue_guidance(request_guidance, prior)
            except ValueError as exc:
                return _UnavailableReply(str(exc))
        handoff_options = {}
        if not self._record_coding_turns and self._llmcore is not None:
            if handoff := await asyncio.to_thread(self._read_history_handoff):
                handoff_options["history_handoff"] = handoff

        previous_attempt = self._provider_attempts.latest
        provider = route.provider if route is not None else self.provider

        # Preferred path: ToolDispatcher — LLMCore.chat() with native tool
        # calling.  The dispatcher runs the chat → tool-call → execute →
        # feed-back loop and prompts interactively for approval-required tools.
        if self._tool_dispatcher is not None:
            try:
                history = None
                observed_dialogue = None
                if self._record_coding_turns:
                    if (_includes_recorded_dialogue(submission)
                            and spec_workflow_scope is None and participant_guidance is None):
                        from wairu.sessions.darwin_dialogue import dialogue_cursor, dialogue_limits

                        if all(dialogue_limits(self._wairu_config_section("darwin"))):
                            observed_dialogue = await asyncio.to_thread(
                                dialogue_cursor, default_journal(), str(Path.cwd().resolve()),
                                self.session_id, self.llmcore_session_id,
                            )
                    history = await saved_history(
                        self._llmcore, self.llmcore_session_id, allow_empty=True, for_archive=True,
                        settled_boundary=await self._settled_history_boundary(),
                    )
                # F6: recall long-term memories relevant to this message and
                # inject them as a delimited context section (empty unless
                # [wairu.memory] long_term is enabled AND results exist).
                # The dispatcher sends the system prompt only on the FIRST
                # chat of the llmcore session (P5) — and llmcore ignores
                # system_message for an existing session — so from the
                # second turn on the block must ride the user message to
                # reach the model at all.
                memory_block = await self._build_long_term_memory_block(user_message)
                observation = self._last_memory_recall
                recalled_block, recall_slot = memory_block, "system_prompt"
                await self._refresh_reference_dirs()
                message = with_reference_dirs(task, self._reference_dirs) if self.active_engine == "lite" else task
                if memory_block and getattr(
                    self._tool_dispatcher, "system_message_sent", False
                ):
                    message = f"{memory_block}\n\n{message}"
                    memory_block = ""
                    recall_slot = "prompt"
                # F7: deliver a freshly-applied persona overlay.  The system
                # prompt only goes out on the first chat of a session (P5), so
                # a mid-session /persona switch must ride the user message to
                # reach the model.  Delivered exactly once per switch.
                message = self._with_pending_persona(message)
                if self._active_persona is not None and self._persona_overlay_pending:
                    if submission is None:
                        self._persona_overlay_pending = False
                system_prompt = self._build_repl_system_prompt(memory_block=memory_block)
                # Pin the chosen image payload before dispatch.
                run_kwargs: dict[str, Any] = {
                    "provider": route.provider if route is not None else self.provider if self.manual_route else None,
                    "model": route.model if route is not None else self.model if self.manual_route else None,
                }
                if route is None and self.manual_route and self._recorded_budget is None:
                    run_kwargs["manual_route"] = True
                    if self.reasoning_effort is not None:
                        run_kwargs["effort"] = self.reasoning_effort
                        if listed_effort:
                            run_kwargs["listed_effort"] = True
                images = draft_images or ()
                if images:
                    if any("saved_ref" in image for image in images):
                        from wairu.sessions.handoff_images import require_vision_route

                        if self._recorded_budget is not None:
                            raise ValueError("Use an unbudgeted direct vision route to reattach a saved image")
                        require_vision_route(self._llmcore, run_kwargs["provider"] or self.provider,
                                             run_kwargs["model"] or self.model)
                        run_kwargs["attachment_references"] = True
                    run_kwargs["attachments"] = list(images)
                    run_kwargs["require_attachments"] = True
                if self._swarm is not None and self._swarm.enabled and self._swarm.allow_fork:
                    await self._swarm.prepare_parent_turn(run_kwargs["provider"], run_kwargs["model"])
                recall = (observation, recalled_block, recall_slot) if isinstance(observation, dict) else None
                if self._record_coding_turns:
                    return await self._open_recorded_turn(
                        user_message, message, system_prompt, run_kwargs, history=history,
                        observed_dialogue=observed_dialogue,
                        **({"submission": submission} if submission is not None else {}),
                        **({"memory_recall": recall} if recall else {}),
                        **({"swarm_task": True} if swarm_task else {}),
                        **({"staged_images": images} if classic_images else {}),
                        **({"spec_workflow_scope": spec_workflow_scope} if spec_workflow_scope is not None else {}),
                        **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
                    )
                if recall:
                    from wairu.sessions.memory_recall import bind_recall

                    self._last_memory_recall = bind_recall(*recall, prompt=message, system_prompt=system_prompt)
                with self._one_turn_swarm() if swarm_task else nullcontext():
                    if spec_workflow_scope is not None:
                        run_kwargs["spec_workflow_scope"] = spec_workflow_scope
                    if request_guidance:
                        run_kwargs["request_guidance"] = request_guidance
                    turn = await self._tool_dispatcher.run_turn(message, system_prompt, **run_kwargs, **handoff_options)
                if classic_images:
                    self.release_staged_images(images)
                reply = clean_assistant_text(turn.response_text)
                if turn.tool_round_limit_reached:
                    self._recorded_notice(tool_limit_notice(turn.tool_round_limit_reached))
                return _UnavailableReply(reply) if turn.moderation is not None or turn.tool_stop else reply
            except UnsettledTurn:
                raise
            except Exception as e:
                if self._record_coding_turns or swarm_task or handoff_options or draft_images:
                    raise
                detail = self._format_llm_error(e, self._provider_attempts.since(previous_attempt), provider=provider)
                logger.warning("%s", detail)
                return _UnavailableReply(detail)

        # Plain chat is used when the session has no dispatcher.
        if self._llmcore is not None:
            try:
                from wairu.repl.route_picker import route_request

                manual_options = {}
                if self.manual_route and route is None and self._recorded_budget is None:
                    manual_options = route_request(
                        self._llmcore, self.provider, self.model, self.reasoning_effort, listed_effort=listed_effort,
                    )
                chat = self._llmcore.chat
                if request_guidance:
                    from wairu.sessions.tool_dispatch import supports_request_guidance

                    if not supports_request_guidance(self._llmcore):
                        return _UnavailableReply("Workspace instructions require compatible llmcore preparation.")
                with self._provider_attempts.tracking():
                    response = await chat(
                        message=task,
                        session_id=self.llmcore_session_id,
                        provider_name=provider,
                        model_name=route.model if route is not None else self.model,
                        enable_rag=False,  # Disable RAG for simple chat
                        **manual_options,
                        **handoff_options,
                        **({"request_guidance": request_guidance} if request_guidance else {}),
                        **self._provider_attempts.options(chat),
                    )
                    if hasattr(response, "__aiter__"):
                        return clean_assistant_text("".join([chunk async for chunk in response]))
                    return clean_assistant_text(str(response))

            except Exception as e:
                detail = self._format_llm_error(e, self._provider_attempts.since(previous_attempt), provider=provider)
                logger.warning("%s", detail)
                return _UnavailableReply(detail)

        # No LLM configured at all (llmcore missing or failed to build): the
        # dev/test stub, clearly labelled as such.
        return _UnavailableReply(await self._simple_response(user_message))

    async def _init_plugins_and_dispatcher(self, client=None, *, route: "RouteChoice | None" = None) -> None:
        """Load plugins and build the ToolDispatcher for interactive tool use.

        Without this, ``wairu run`` chats with no tools.  With it, the REPL
        gains the same tool surface as ``wairu fly`` — file/web/shell/etc. —
        with interactive HITL approval for ``requires_approval`` tools.
        Non-fatal: on any failure the REPL falls back to plain chat.
        """
        client = self._llmcore if client is None else client
        if client is None:
            return
        provider = route.provider if route is not None else self.provider
        model = route.model if route is not None else self.model
        # SF-1: build the [wairu.moderation] guard BEFORE the broad try below
        # (None = disabled, the default no-op path).  Kept outside the
        # try/except on purpose: were an enabled-but-broken moderation config
        # swallowed here, the REPL would fall back to unmoderated plain chat —
        # a silent fail-open.  Failing loudly is the fail-safe choice.
        from wairu.sessions.moderation import build_moderation_guard

        moderation = build_moderation_guard(self._wairu_config_section("moderation"))
        stream_text = stream_text_from_config(self._wairu_config_section("protocol"))
        registry = None
        try:
            from wairu.plugins.registry import PluginRegistry, inject_llmcore_into_plugins

            # F6: the memory plugin must resolve its [wairu.memory]
            # long_term gate from THIS session's effective config (which
            # honors --config), not from its own user-config fallback.
            from wairu.plugins.registry import workspace_plugin_config

            plugin_config = workspace_plugin_config(
                self._wairu_config_section("plugins"),
                managed_execution=(
                    self._wairu_config_section("managed_execution") if self._record_coding_turns else None
                ),
                **({"batch_reads_default": True} if self.active_engine == "lite" and self._batch_reads_default else {}),
            )
            if self._record_coding_turns:
                jobs = plugin_config.setdefault("jobs", {})
                jobs.setdefault("background_reviews", True)
                jobs.setdefault("council_archive_proposals", jobs["background_reviews"] is True or jobs.get("enabled") is True)
            memory_section = self._wairu_config_section("memory")
            if memory_section:
                plugin_config["memory"] = dict(memory_section)
            # F12: honor [wairu.plugins.media] (enabled + max_bytes) from this
            # session's effective config; the plugin defaults to enabled.
            media_section = self._wairu_config_section("plugins").get("media")
            if isinstance(media_section, dict) and media_section:
                plugin_config["media"] = dict(media_section)
            todos_section = self._wairu_config_section("plugins").get("todos")
            if isinstance(todos_section, dict) and todos_section:
                plugin_config["todos"] = dict(todos_section)
            # F9: the web plugin resolves native_search routing from
            # [wairu.plugins.web] (native_search = auto|on|off, default auto).
            web_section = self._wairu_config_section("plugins").get("web")
            if isinstance(web_section, dict) and web_section:
                plugin_config["web"] = dict(web_section)
            # F10: the subagents plugin resolves [wairu.subagents] (enabled +
            # budgets + allow_tools) from THIS session's effective config; it
            # is disabled by default (advertises no tools).
            subagents_section = self._wairu_config_section("subagents")
            if isinstance(subagents_section, dict) and subagents_section:
                plugin_config["subagents"] = dict(subagents_section)

            registry = PluginRegistry(auto_enable_builtin=True, plugin_config=plugin_config)
            command_handler = self._command_handler
            plugin_commands = []
            try:
                await registry.discover_and_load()
                await registry.notify_session_start(self.session_id)
                await inject_llmcore_into_plugins(
                    registry, client, session_id=self.session_id,
                    research_store_dir=self._wairu_config_section("research").get("host_store_dir", ""),
                )
                if command_handler is not None:
                    try:
                        plugin_commands = await command_handler.collect_plugin_commands(registry)
                    except Exception as exc:
                        logger.warning("Plugin command registration skipped: %s", exc)
            except asyncio.CancelledError:
                with suppress(Exception):
                    await registry.notify_session_end(self.session_id)
                with suppress(Exception):
                    await registry.shutdown()
                raise

            self._plugin_registry = registry

            # W3: register plugin tools ONCE as runtime runes through the
            # session RuneCatalog ([wairu.grimoire.tool_policy] applied
            # before rune creation); MCP tools join lazily via catalog.sync
            # on the dispatcher's first aggregation.
            self._rune_catalog = self._build_rune_catalog(registry)

            # F8: optional Grimoire facade + procedural selector for /skills and
            # the one-line skill suggestion hint (needs the plugin registry for
            # tool-inventory filtering). Best-effort; default OFF.
            self._init_grimoire_procedural()

            tools = registry.get_all_tools()
            # F3: pre-image snapshots under <cwd>/.wairu/undo so /undo can
            # revert the most recent approved file mutation.
            try:
                from wairu.sessions.undo import UndoManager

                self._undo_manager = UndoManager(journal=default_journal())
            except Exception as e:
                logger.debug(f"Undo manager unavailable: {e}")
                self._undo_manager = None
            from wairu.repl.council_tool import launch_reviewed_lite_council
            from wairu.sessions.coordination_roles import persona_catalog
            from wairu.sessions.participants import check_participant_persona

            self._tool_dispatcher = ToolDispatcher(
                client,
                self.llmcore_session_id,
                provider=provider,
                model=model,
                tools=tools,
                # F1 + F8: MCP-backed tools and Grimoire rune skills join the
                # bus as PR-1 sources.
                sources=(self._build_mcp_sources() + self._build_grimoire_sources())
                or None,
                approval_callback=self._repl_approve_tool,
                launch_recovered_council=partial(launch_reviewed_lite_council, self),
                workspace_edit_permission=self._permits_workspace_edits,
                participant_check=lambda member: check_participant_persona(persona_catalog(self._require_grimoire_runtime()), member),
                # Interactive mode: feed a denial back so the model can respond
                # within the same turn (no cross-iteration deferral like fly).
                defer_pending_approvals=False,
                # F2: stream tokens into the live renderer (TUI only) and
                # surface one-line tool-activity entries as tools execute.
                on_token=self._on_stream_token if self.enable_tui else None,
                on_tool_activity=self._on_tool_activity,
                on_provider_wait=self._recorded_notice,
                detached_review_check=self._check_detached_review_credentials,
                provider_attempts=self._provider_attempts,
                undo_manager=self._undo_manager,
                # F3: [wairu.hooks] pre/post-tool commands (None = disabled).
                hooks=self._hook_runner,
                # R-2: [wairu.protocol] tool_role guard ("auto" default).
                tool_role=tool_role_mode_from_config(self._wairu_config_section("protocol")),
                keep_coding_journal_open=keep_coding_journal_open_from_config(self._wairu_config_section("protocol")),
                coding_loop=self._record_coding_turns or coding_loop_from_config(
                    self._wairu_config_section("protocol"), schema_budget=self.tool_schema_budget,
                ),
                tool_schema_budget=self.tool_schema_budget,
                tool_schema_eager=eager_tools_from_config(self._wairu_config_section("protocol")),
                tool_search_exact_names=exact_tool_search_from_config(self._wairu_config_section("protocol")),
                max_tool_rounds=self.tool_round_limit,
                tool_limit_synthesis=True,
                local_skills=True,
                skilldocs=self._require_grimoire_runtime().skilldocs,
                tool_inventory_sources=self._tool_inventory_sources,
                stream_tools=self._wairu_config_section("protocol").get("stream_tools") is True,
                stream_text=stream_text,
                stream_idle_seconds=stream_idle_seconds_from_config(
                    self._wairu_config_section("protocol"),
                ),
                program_config=self._config if self._wairu_config_section("protocol").get("program_tools") is True else None,
                # SF-1: [wairu.moderation] guard (None = disabled, the default).
                moderation=moderation,
                tool_allow=self._active_persona.tool_allow if self._active_persona is not None else None,
                # Interactive chat: answer the user directly with the tool
                # results — no GOAL_COMPLETE / NEEDS_ESCALATION scaffolding
                # (that is for the fly loop's completion detection and leaks
                # into a single-turn REPL reply).
                continuation_instruction=self._require_grimoire_runtime().render(
                    "wairu/turn/continuation_direct_answer"
                ),
                # W3: catalog policy stamping + lazy MCP sync.
                rune_catalog=self._rune_catalog,
            )
            self.attach_ui(self._ui)
            # F10: wire the subagents plugin to this session's live parent
            # context (tool inventory + persona allowlist + usage tally) now
            # that the dispatcher exists. No-op unless [wairu.subagents] is on.
            self._configure_subagents_plugin(registry, provider=provider, model=model)
            logger.info("REPL tool calling enabled: %d tool(s) available", len(tools))
        except Exception as e:
            logger.warning(f"REPL plugin/dispatcher init skipped (plain chat): {e}")
            if registry is not None:
                with suppress(Exception):
                    await registry.notify_session_end(self.session_id)
                with suppress(Exception):
                    await registry.shutdown()
            self._plugin_registry = None
            self._tool_dispatcher = None
        else:
            if command_handler is not None:
                try:
                    for spec in plugin_commands:
                        command_handler.registry.register(spec)
                except Exception as exc:
                    logger.warning("Plugin command registration skipped: %s", exc)
        self._moderation_guard = moderation

    async def _activate_route_client(self, client, route: "RouteChoice") -> None:
        """Complete startup when a route explicitly selects a usable provider."""
        if getattr(self, "_portable_import", None):
            from wairu.sessions.portable import validate_portable_session

            await validate_portable_session(client, default_journal(), str(Path.cwd().resolve()), self.session_id)
        if self._hook_runner is not None:
            self._hook_runner.protect_provider_keys(getattr(client, "config", None))
        try:
            await self._init_plugins_and_dispatcher(client, route=route)
        except Exception:
            raise ValueError(
                "Could not activate the selected route. Check the session configuration, including [wairu.moderation]."
            ) from None
        self._llmcore = client

    def _new_rune_catalog(self, runtime):
        from wairu.plugins.rune_catalog import RuneCatalog

        section = self._wairu_config_section("grimoire")
        return RuneCatalog(
            runtime,
            tool_policy=section.get("tool_policy"),
            rune_id_prefix=str(section.get("rune_id_prefix") or "wairu/plugins"),
            tool_tags=[str(item) for item in section.get("tool_tags", []) or []],
            overwrite=bool(section.get("overwrite_plugin_runes", True)),
            register_runes=section.get("register_plugin_tools", True) is not False,
        )

    def _build_rune_catalog(self, registry: Any) -> Optional[Any]:
        """Build the session RuneCatalog and register plugin tools (W3).

        Best-effort: a failure leaves the REPL on pass-through policy (the
        decorator defaults) with a warning — tool execution still works.
        """
        try:
            catalog = self._new_rune_catalog(self._require_grimoire_runtime())
            get_enabled = getattr(registry, "get_enabled", None)
            if callable(get_enabled):
                for plugin in list(get_enabled()):
                    tools = plugin.get_tools()
                    if tools:
                        catalog.register_plugin(
                            str(getattr(plugin, "name", "wairu")),
                            tools,
                            version=str(getattr(plugin, "version", "1.0.0")),
                        )
            else:
                catalog.register_plugin("wairu", registry.get_all_tools())
            return catalog
        except Exception as e:
            logger.warning("Rune catalog skipped (pass-through policy): %s", e)
            return None

    def _configure_subagents_plugin(self, registry: Any, *, provider: str | None, model: str | None) -> None:
        """Wire the F10 subagents plugin to this session's parent context.

        Hands the plugin the live parent :class:`ToolDispatcher` (source of the
        child tool inventory, persona allowlist, and usage tally) plus the
        session provider/model and a live child-activity sink.  Best-effort:
        any failure (plugin missing/disabled, unexpected shape) leaves the
        session working with no delegation tools.
        """
        try:
            plugin = registry.get("subagents")
            if plugin is None or not hasattr(plugin, "configure_parent"):
                return
            plugin.configure_parent(
                dispatcher=self._tool_dispatcher,
                provider=provider,
                model=model,
                on_child_activity=self._on_child_activity,
            )
            from wairu.plugins.swarm import LocalSwarm

            from wairu.sessions.journal import default_journal

            self._swarm = LocalSwarm(
                self._tool_dispatcher, plugin, journal=default_journal(),
                runtime=self._require_grimoire_runtime(),
                worker_capture=self._worker_trace_capture(),
                worker_compaction_config=self._wairu_config_section("swarm_compaction"),
                worker_darwin_config=self._wairu_config_section("swarm_darwin"),
                spec_config=self._wairu_config_section("spec_workflows"),
                recorded_parent=lambda: self._record_coding_turns or self._recorded_darwin_swarm(),
            )
            self._tool_dispatcher.add_source(self._swarm)
        except Exception as e:
            logger.debug(f"Subagents plugin wiring skipped: {e}")

    def _worker_trace_capture(self):
        if not self._trace_workers or self._trace_dir is None:
            return None
        from wairu.sessions.trace_capture import WorkerCapture

        return WorkerCapture(
            self._trace_dir, context=self._trace_context, http=self._trace_http, notice=self._notice_trace,
            http_bodies=self._trace_worker_http_bodies,
        )

    def _on_child_activity(
        self, child_index: int, tool_name: str, arguments: dict, status: str
    ) -> None:
        """Surface a subagent's tool activity as a dim child-prefixed line (F10/F2).

        Reuses the F2 activity formatter, prefixed with the child ordinal, so
        live child progress reads like the parent's own tool lines. Best-effort
        — a rendering failure never disturbs the running worker.
        """
        try:
            if tool_name:
                self._tools_used.add(str(tool_name))
            line = format_tool_activity_line(tool_name, arguments, status)
            if line is None:
                return
            console.print(f"[dim]  ↳ subagent {child_index}:[/dim] {line}")
        except Exception as e:
            logger.debug(f"Child activity line skipped: {e}")

    async def reload_configuration(self) -> str:
        from wairu.repl.config_reload import reload_mcp_configuration

        async with self._config_reload_lock:
            return await reload_mcp_configuration(self)

    async def reconnect_mcp_server(self, name: str) -> str:
        from wairu.repl.config_reload import reconnect_mcp_server

        async with self._config_reload_lock:
            return await reconnect_mcp_server(self, name)

    def _build_mcp_sources(self) -> list[Any]:
        """Construct MCP tool sources from ``[wairu.mcp.servers.*]`` (F1).

        Sources connect lazily on their first dispatcher turn, so this never
        spawns a process; with zero MCP config it returns ``[]`` and the
        REPL behaves exactly as before.  Never raises — a broken MCP config
        degrades to no MCP tools with a warning.
        """
        try:
            from wairu.plugins.mcp_bridge import MCPToolSource, load_mcp_config, load_mcp_server_configs

            self._mcp_server_configs = load_mcp_server_configs(load_mcp_config(self.config_path))
            self._mcp_sources = [MCPToolSource(server) for server in self._mcp_server_configs if server.enabled]
        except Exception as e:
            logger.warning(f"MCP tool sources skipped: {e}")
            self._mcp_sources = []
        return list(self._mcp_sources)

    def _tool_inventory_sources(self, tools: list[dict]) -> list[dict]:
        from wairu.repl.tool_inventory import inspect_sources

        return [asdict(row) for row in inspect_sources(self, tools)]

    def _build_grimoire_sources(self) -> list[Any]:
        """Construct Grimoire rune tool sources from ``[wairu.grimoire.skills]`` (F8).

        Sources load their repo lazily on the first dispatcher turn; with
        skills disabled (the default) this returns ``[]`` and the REPL behaves
        exactly as before.  Never raises — a broken grimoire config degrades to
        no rune tools with a warning.
        """
        try:
            from wairu.plugins.grimoire_runes import build_rune_sources

            # W3: skills read the SHARED composed instance when available.
            shared = (
                self._grimoire_runtime.grimoire
                if self._grimoire_runtime is not None
                else None
            )
            self._grimoire_sources = list(
                build_rune_sources(
                    self._wairu_config_section("grimoire"), grimoire=shared
                )
            )
        except Exception as e:
            logger.warning(f"Grimoire rune tool sources skipped: {e}")
            self._grimoire_sources = []
        return list(self._grimoire_sources)

    def _init_grimoire_procedural(self) -> None:
        """Wire the optional Grimoire facade + procedural selector (F8).

        Gated by ``[wairu.grimoire.skills] enabled`` (which itself requires
        ``[wairu.grimoire] enabled`` and a ``repo_path``) AND
        ``procedural_selection_enabled`` (default true).  Best-effort: any
        unavailability degrades to no facade/selector — the REPL keeps working
        and simply shows no skill hints.
        """
        self._grimoire = None
        self._grimoire_procedural_selector = None
        section = self._wairu_config_section("grimoire")
        try:
            from wairu.plugins.grimoire_runes import GrimoireSkillsConfig

            skills_config = GrimoireSkillsConfig.from_section(section)
        except Exception as e:
            logger.debug("Grimoire skills config skipped: %s", e)
            return
        if not skills_config.enabled:
            return
        if section.get("procedural_selection_enabled", True) is False:
            return
        try:
            from wairu.integrations.grimoire_procedural import (
                GrimoireProceduralSelectionConfig,
                GrimoireProceduralSelector,
            )

            # W3: read the session's SHARED composed instance (user overlay
            # included) instead of loading a standalone repo.
            self._grimoire = self._require_grimoire_runtime().grimoire
            self._grimoire_procedural_selector = GrimoireProceduralSelector(
                self._grimoire,
                plugin_registry=self._plugin_registry,
                config=GrimoireProceduralSelectionConfig.from_section(section),
            )
            logger.info("Grimoire procedural selector ready for REPL skill hints")
        except ImportError:
            logger.info("Grimoire skills enabled but grimoire is not installed")
            self._grimoire = None
            self._grimoire_procedural_selector = None
        except Exception as e:
            logger.warning("Grimoire procedural selector skipped: %s", e)
            self._grimoire = None
            self._grimoire_procedural_selector = None

    async def _maybe_show_skill_suggestion(self, message: str) -> None:
        """Show a one-line Grimoire skill/recipe hint for this turn (F8).

        Best-effort: no-op unless the procedural selector is wired (skills
        enabled) and a spell or rune command matches the message intent.  These
        are planning hints only — execution still goes through the normal tools
        and approval flow.  Any failure is swallowed so chat never breaks.
        """
        selector = self._grimoire_procedural_selector
        if selector is None:
            return
        try:
            selection = await selector.select_for_goal(message)
        except Exception as e:
            logger.debug("Grimoire skill suggestion skipped: %s", e)
            return
        if not getattr(selection, "has_matches", False):
            return

        spells = getattr(selection, "spells", ()) or ()
        tools = getattr(selection, "tools", ()) or ()
        if spells:
            top = spells[0]
            label = f"{top.spell_id}"
            if top.name and top.name != top.spell_id:
                label += f" ({top.name})"
            detail = top.description or top.highlight or ""
        elif tools:
            top = tools[0]
            label = f"{top.rune_id}::{top.command_name}"
            detail = top.description or top.highlight or ""
        else:
            return
        detail = " ".join(str(detail).split())
        if len(detail) > 90:
            detail = detail[:87] + "..."
        suffix = f" — {detail}" if detail else ""
        console.print(
            f"[dim]\U0001f4a1 skill hint: {label}{suffix}  (/skills to explore)[/dim]"
        )

    async def task_view(self):
        from wairu.sessions.session_tasks import read_tasks

        if self._record_coding_turns:
            view = await asyncio.to_thread(read_tasks, default_journal(), str(Path.cwd().resolve()), self.session_id)
            if view["at"] or (self._tool_dispatcher and self._tool_dispatcher.recorded_task_policy()):
                return view
        registry = self._plugin_registry
        if registry is not None and registry.is_enabled("todos") and (plugin := registry.get("todos")):
            return await plugin.todo_read()
        return {"count": 0, "todos": []}

    async def _maybe_show_todo_panel(self) -> None:
        """Render the compact plan panel when the todos plugin has items (F2).

        Best-effort and TUI-only: any failure (plugin missing/disabled,
        unexpected payload) silently skips the panel.
        """
        if not self.enable_tui or self._plugin_registry is None:
            return
        try:
            data = await self.task_view()
            todos = data["todos"]
            if todos or data.get("at"):
                if self._ui is not None:
                    self._ui.todos(todos)
                else:
                    console.print(create_todo_panel(todos))
        except Exception as e:
            logger.debug(f"Todo panel skipped: {e}")

    def _on_stream_token(self, delta: str):
        """Dispatcher ``on_token`` callback → route to the active renderer (F2)."""
        if self._ui is not None:
            return self._ui.token(delta)
        renderer = self._stream_renderer
        if renderer is not None:
            renderer.on_token(delta)

    def _on_tool_activity(self, tool_name: str, arguments: dict, status: str):
        """Dispatcher ``on_tool_activity`` callback → one-line activity entry (F2)."""
        # F6: remember which tools ran this session (episodic capture).
        if tool_name:
            self._tools_used.add(str(tool_name))
        if self._ui is not None:
            return self._ui.tool_activity(tool_name, arguments, status)
        renderer = self._stream_renderer
        if renderer is not None:
            renderer.tool_activity(tool_name, arguments, status)
            return
        # Non-TUI mode: plain permanent lines.
        line = format_tool_activity_line(tool_name, arguments, status)
        if line is not None:
            console.print(line)

    async def _prompt_recorded_question(self, question):
        from wairu.sessions.user_questions import QuestionFormDraft, describe_question, parse_question_command

        if self._ui is not None:
            if prompt := getattr(self._ui, "prompt_question", None):
                return await prompt(question)
            from rich.markup import escape

            if "questions" not in question:
                self._ui.system(escape(describe_question(question)))
            self._ui.system(f"Answer from an attached terminal for turn {question['turn_id']}")
            return None
        renderer = self._stream_renderer
        if renderer is not None:
            renderer.pause()
        form = QuestionFormDraft(question) if "questions" in question else None
        console.print(form.describe() if form else describe_question(question), markup=False, highlight=False)
        try:
            while True:
                draft = await self._prompt_turn_input("Question answer> ")
                if draft == "/quit":
                    return None
                try:
                    if form is None:
                        return parse_question_command(question, draft)
                    if answer := form.apply(draft):
                        return answer
                    console.print(form.describe(), markup=False, highlight=False)
                except ValueError as exc:
                    console.print(str(exc), markup=False)
        except (EOFError, KeyboardInterrupt):
            return None
        finally:
            if renderer is not None:
                renderer.resume()

    async def _repl_approve_tool(
        self,
        tool_def: Any,
        arguments: dict,
        context: Any = None,
    ) -> bool:
        """Interactively ask the user to approve a high-risk tool call.

        The live stream region (if any) is paused while prompting so the
        approval question is not overdrawn by the spinner/stream (F2).
        For mutating file tools the dispatcher passes an
        ``ApprovalContext`` whose diff preview is rendered above the
        prompt (F3).  When a full-screen TUI bridge is attached (F2 "Full")
        the approval is delegated to it (rendered as a modal) instead.
        """
        if self._ui is not None:
            return await self._ui.approve(tool_def, arguments, context)
        renderer = self._stream_renderer
        if renderer is not None:
            renderer.pause()
        try:
            risk = getattr(tool_def, "risk_level", "unknown")
            console.print(
                f"\n[yellow]⚠ Tool '{tool_def.name}' (risk={risk}) requests to run:[/yellow]"
            )
            review = getattr(context, "review_arguments", None) or arguments
            console.print(f"  {review}", markup=False, highlight=False)
            preview = getattr(context, "preview", None)
            if preview is not None and getattr(preview, "diff", ""):
                console.print(
                    create_diff_panel(
                        preview.diff,
                        path=getattr(preview, "path", ""),
                        is_creation=bool(getattr(preview, "is_creation", False)),
                    )
                )
            can_remember = getattr(context, "can_remember_shell", False)
            remember_option = "(r approves and remembers for 1h) " if can_remember else ""
            try:
                answer = (await self._prompt_turn_input(f"Approve {tool_def.name}? [y/N] {remember_option}")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if answer == "r" and can_remember:
                context.remember_shell = True
                return True
            return answer in ("y", "yes")
        finally:
            if renderer is not None:
                renderer.resume()

    # ------------------------------------------------------------------
    # Runtime engine toggle (task): lite | darwin | auto
    # ------------------------------------------------------------------

    def _config_default_engine(self) -> str:
        """Startup engine implied by config: ``auto`` if repl_routing else ``lite``.

        The historical ``[wairu.darwin] repl_routing`` gate (route COMPLEX turns
        to Darwin via the F5 router) maps exactly onto ``auto`` mode; with it
        off the default is the ``lite`` ToolDispatcher path.
        """
        section = self._wairu_config_section("darwin")
        return "auto" if bool(section.get("repl_routing", False)) else "lite"

    @property
    def active_engine(self) -> str:
        """Return the turn's chosen engine or the terminal's selected mode."""
        return self._turn_engine.get() or self._engine_override or self._config_default_engine()

    @property
    def _record_coding_turns(self) -> bool:
        return self._lite_recording and self.active_engine != "darwin"

    @property
    def recorded_auto(self) -> bool:
        return self.active_engine == "auto" and self._lite_recording

    @contextmanager
    def use_recorded_engine(self, engine: str):
        """Use the concrete engine of an Auto turn in this task and its tools."""
        if not self.recorded_auto:
            yield
            return
        token = self._turn_engine.set(engine)
        try:
            yield
        finally:
            self._turn_engine.reset(token)

    @property
    def darwin_available(self) -> bool:
        """Whether the Darwin engine can be used this session (task).

        Best-effort pre-check for the ``/engine`` command: requires a live
        LLMCore and no prior "Darwin unavailable" marker. Auto mode can
        still use Lite if a later Darwin setup attempt fails.
        """
        return self._llmcore is not None and not self._darwin_unavailable

    def can_admit_response_schema(self, engine: str) -> bool:
        if engine in ("lite", "auto"):
            return self._lite_recording
        return engine == "darwin" and self.darwin_recording_enabled

    @property
    def darwin_recording_enabled(self) -> bool:
        return (self.guarded_darwin
                or self._wairu_config_section("darwin").get("repl_record_turns", self._lite_recording) is True
                or getattr(self._ui, "requires_recorded_darwin", False) is True)

    @property
    def guarded_darwin(self) -> bool:
        return self.active_engine == "darwin" and self._recorded_budget is not None

    async def select_engine(self, engine: str) -> tuple[bool, str]:
        target = normalize_engine(engine)
        if target is not None and target != self.active_engine:
            if pending := await self._pending_recorded_turn():
                return False, f"Turn {pending} is pending. Use /recovery before switching engines."
            if target != "lite" and not (target == "auto" and self._lite_recording):
                plan = await self._session_plan(execution=True)
                if plan_pin(plan) or plan.get("execution"):
                    return False, "Finish or leave the active plan with /plan before switching engines."
        return self.set_engine(engine)

    def set_engine(self, engine: str) -> tuple[bool, str]:
        """Switch the runtime engine for subsequent turns (task, ``/engine``).

        Args:
            engine: One of ``lite`` / ``darwin`` / ``auto`` (case-insensitive).

        Returns:
            ``(changed, message)`` — ``changed`` is ``True`` when the active
            engine was updated.  A ``darwin``/``auto`` request while Darwin is
            unavailable leaves the current engine in place (``changed`` False)
            with an explanatory message; an invalid name is likewise rejected.
        """
        normalized = normalize_engine(engine)
        if normalized is None:
            return False, (
                f"Unknown engine '{engine}'. Choose one of: "
                f"{', '.join(VALID_ENGINES)}."
            )
        if normalized == self.active_engine:
            return False, f"Engine already '{normalized}'."
        if self._recorded_budget is not None:
            return False, "Open a new conversation to change engines for this budgeted run."
        recorded = self._lite_recording and normalized != "darwin"
        auto_switch = self._lite_recording and "auto" in (self.active_engine, normalized)
        if auto_switch and normalized == "darwin" and self._swarm is not None and self._swarm.enabled:
            if self._swarm_needs_lite():
                return False, "The active Swarm grant requires Lite. Use /swarm off before selecting Darwin."
            if not self.darwin_recording_enabled:
                return False, "Enable Darwin recording or use /swarm off before selecting Darwin."
        if self._required_edit_paths and not recorded:
            return False, "The named edit requirements are bound to Lite for this conversation."
        if self.required_check is not None and (recorded != self._record_coding_turns
                                                or (not recorded and normalized != "darwin")):
            return False, "Clear the required shell check with /verify off before switching engines."
        if self.response_schema is not None and not self.can_admit_response_schema(normalized):
            return False, "Use /schema off before switching to an engine without recorded schema support."
        # darwin/auto both need a working Darwin manager; lite never does.
        if ((normalized == "darwin" and not self.darwin_available)
                or (normalized == "auto" and self._llmcore is None)):
            reason = (
                "no LLM is configured"
                if self._llmcore is None
                else "the Darwin engine was marked unavailable this session"
            )
            return False, (
                f"Cannot switch to '{normalized}' — {reason}. "
                f"Staying on '{self.active_engine}'."
            )
        if self._tool_dispatcher is not None:
            protocol = self._wairu_config_section("protocol")
            rounds = protocol if self._tool_round_limit is None else {"max_tool_rounds": self._tool_round_limit}
            try:
                round_limit = max_tool_rounds_from_config(rounds, recorded=recorded)
                coding_loop = recorded or coding_loop_from_config(protocol, schema_budget=self.tool_schema_budget)
            except ValueError as exc:
                return False, str(exc)
            self._tool_dispatcher.max_tool_rounds = round_limit
            self._tool_dispatcher.coding_loop = coding_loop
        if self._swarm is not None and not auto_switch:
            self._swarm.set_enabled(False)
        self._engine_override = normalized
        if self.conversation_goal_armed and not recorded:
            self.conversation_goal_armed = None
            return True, f"Engine switched to '{normalized}'. Use /goal resume in recorded Lite or Auto to continue the goal."
        return True, f"Engine switched to '{normalized}'."

    # ------------------------------------------------------------------
    # F4: COMPLEX-turn routing to the streaming Darwin engine
    # ------------------------------------------------------------------

    def _is_complex_goal(self, message: str) -> bool:
        if self._router is None:
            return False
        try:
            classification = self._router.classify(message)
            complexity = getattr(classification, "complexity", None)
            return getattr(complexity, "value", complexity) == "complex"
        except Exception as exc:
            logger.debug("Darwin routing classification skipped: %s", exc)
            return False

    async def _maybe_run_darwin_turn(
        self, message: str, *, route=None, listed_effort: bool = False, request_guidance: str | None = None,
        display_prompt: str | None = None, inline_images=(), background_reply=None, attached_submission=None,
        darwin_findings: dict | None = None, staged_images=(), local_followup: Followup | None = None,
        participant_guidance: dict | None = None,
    ) -> Optional[str]:
        """Route a turn through the streaming Darwin engine per the active engine.

        Consults :attr:`active_engine` (task):

        * ``lite``   — never routes; returns ``None`` so the turn takes the
          default ToolDispatcher path.
        * ``darwin`` — forces EVERY turn through Darwin (no F5 gate).
        * ``auto``   — the F5 heuristic classifier decides; only turns
          classified ``complex`` route (the historical ``repl_routing``
          behaviour).

        Setup failures fall through to the normal dispatcher path. Once the
        cycle starts, a failure is reported as an interrupted turn.

        Returns:
            The Darwin answer or interruption message, or ``None`` to
            handle the turn normally.
        """
        engine = self.active_engine
        if engine == "lite":
            return None
        if self._llmcore is None or self._darwin_unavailable:
            return None
        if engine == "auto" and background_reply is None and not self._is_complex_goal(message):
            return None
        # engine == "darwin" falls through here unconditionally (all turns).

        # SF-1: the Darwin path drives llmcore's cognitive cycle directly and
        # returns before ToolDispatcher.run_turn, so the dispatcher's pre-flight
        # INPUT moderation never runs for a routed turn.  Moderate the input
        # HERE — otherwise exactly the higher-risk COMPLEX turns the operator
        # routed to Darwin would go unmoderated.  A BLOCK is surfaced to the
        # user and the turn is NOT run (matching the dispatcher's block text);
        # disabled ([wairu.moderation] default OFF) is a no-op.
        blocked = await self._moderate_darwin_input(message)
        if blocked is not None:
            notice = f"Blocked by moderation: {blocked}"
            return _UnavailableReply(notice) if local_followup or inline_images else notice

        manager = await self._ensure_repl_darwin_manager()
        if manager is None:
            return None
        return await self._run_darwin_turn(
            message, manager, route=route, listed_effort=listed_effort, request_guidance=request_guidance,
            **({"display_prompt": display_prompt} if display_prompt is not None else {}),
            **({"inline_images": inline_images} if inline_images else {}),
            **({"staged_images": staged_images} if staged_images else {}),
            **({"background_reply": background_reply} if background_reply else {}),
            **({"attached_submission": attached_submission} if attached_submission else {}),
            **({"local_followup": local_followup} if local_followup else {}),
            **({"darwin_findings": darwin_findings} if darwin_findings is not None else {}),
            **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
        )

    async def _moderate_darwin_input(self, message: str) -> Optional[str]:
        """Pre-flight moderation of a REPL-Darwin turn input (SF-1).

        The Darwin routing path bypasses the ToolDispatcher's moderation seam,
        so this is the wairu-owned input-moderation boundary for routed turns.

        Returns:
            The block reason when moderation is enabled and the input is
            BLOCKED; ``None`` when moderation is disabled (the default) or the
            input is allowed/empty.  Fail-safe (gateway error while enabled ⇒
            BLOCK) is preserved by the guard's ``moderate()`` delegate.
        """
        guard = self._moderation_guard
        if guard is None or not message or not message.strip():
            return None
        decision = await guard.check(message, context="input")
        return None if decision.allowed else decision.reason

    async def _ensure_repl_darwin_manager(self) -> Optional[Any]:
        """Lazily build the Darwin manager for REPL routing (once per session).

        Reuses this REPL's LLMCore instance and bridges the REPL's plugin
        tools with interactive approval (F3 diff previews) and the
        pre/post-tool hooks.  Any failure marks Darwin unavailable for the
        rest of the session (one warning, no retry storm).
        """
        if self._darwin_manager is not None:
            return self._darwin_manager
        try:
            factory = getattr(self._llmcore, "create_enhanced_agent_manager", None)
            if factory is None:
                raise RuntimeError("LLMCore does not expose create_enhanced_agent_manager()")
            manager = factory()
            if asyncio.iscoroutine(manager):
                manager = await manager

            from wairu.sessions.darwin_stream import keep_wairu_tool_catalog, streaming_available

            if not streaming_available(manager):
                raise RuntimeError("llmcore cognitive-cycle streaming surface unavailable")
            keep_wairu_tool_catalog(manager)

            if self._plugin_registry is not None:
                from wairu.sessions.darwin_stream import register_plugin_tools

                count = register_plugin_tools(
                    manager,
                    self._plugin_registry.get_all_tools(),
                    impl_key_prefix=f"wairu.repl.{self.session_id}",
                    make_handler=self._make_repl_darwin_tool_handler,
                    # W3: same rune-carried policy as the lite dispatcher.
                    rune_catalog=self._rune_catalog,
                )
                logger.info("REPL Darwin routing: bridged %d tool(s)", count)

            self._darwin_manager = manager
            return manager
        except Exception as e:
            logger.warning(f"REPL Darwin routing unavailable: {e}")
            self._darwin_unavailable = True
            return None

    async def _darwin_verifier_receipts(self):
        from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts

        receipts = DarwinVerifierReceipts(self.session_id)
        await asyncio.to_thread(receipts.load)
        return receipts

    def _darwin_verifier_authority(self, tool):
        from wairu.sessions.darwin_stream import darwin_tool_metadata
        from wairu.sessions.tool_dispatch import tool_argument_schema

        persona = self._active_persona
        allowed = getattr(persona, "tool_allow", None)
        if allowed is not None and "run_command" not in allowed:
            raise ValueError("The required shell check needs run_command in the active persona's tool grants.")
        return contract_digest({
            "tool": darwin_tool_metadata(tool), "schema": tool_argument_schema(tool),
            "persona": getattr(persona, "name", None), "grants": allowed,
            **{name: self._wairu_config_section(name) for name in ("plugins", "hooks", "moderation", "grimoire")},
        })

    def _bind_darwin_verifier(self, check, manager):
        tools = self._plugin_registry.get_all_tools() if self._plugin_registry is not None else ()
        authority = self._darwin_verifier_authority(check.bind_native_shell(tools))
        manager_tools = getattr(manager, "_tool_manager", None)
        implementation = getattr(manager_tools, "get_implementation_key", None)
        if not callable(implementation) or implementation("run_command") is None:
            raise ValueError("Interactive Darwin could not register the required local verifier.")
        return manager_tools, authority

    def _darwin_recovery_moderation(self):
        from wairu.sessions.moderation import build_moderation_guard

        if self._moderation_guard is not None:
            return self._moderation_guard
        try:
            return build_moderation_guard(self._wairu_config_section("moderation"))
        except Exception:
            raise ValueError("The configured moderation service is unavailable. Restore it to resume Darwin.") from None

    async def _resume_darwin_verifier(self, receipts) -> str:
        from wairu.plugins.registry import workspace_plugin_config
        from wairu.sessions.darwin_check import DarwinCompletionCheck
        from wairu.sessions.darwin_terminal_verifier import local_verifier_tool, run_local_verifier

        opening_seq = receipts.opening_seq
        with receipts.writer.claim():
            await asyncio.to_thread(receipts.load)
            if receipts.opening_seq != opening_seq:
                raise ValueError("The saved verifier changed. Refresh /recovery before continuing.")
            if receipts.admitted:
                raise ValueError("The verifier outcome is unknown. Inspect the shell and worktree, then use /recovery.")
            if receipts.abandoned:
                raise ValueError("This verifier was abandoned.")
            if receipts.report is None:
                check = DarwinCompletionCheck(receipts.opening["arguments"], test_policy=receipts.verifier_test_policy)
                async with AsyncExitStack() as scope:
                    if self._plugin_registry is not None:
                        tool = check.bind_native_shell(self._plugin_registry.get_all_tools())
                    else:
                        plugins = workspace_plugin_config(self._wairu_config_section("plugins"))
                        tool = await scope.enter_async_context(local_verifier_tool(
                            check, shell_config=plugins.get("shell"), provider_config=self._config,
                            catalog=self._new_rune_catalog(None),
                        ))
                    if self._darwin_verifier_authority(tool) != receipts.opening["authority"]:
                        raise ValueError("The verifier's persona or tool policy changed. Restore its original settings.")
                    moderation = self._darwin_recovery_moderation()
                    self._recorded_notice("Resuming the saved verifier against the current workspace.")
                    trace = await self._open_darwin_trace()
                    exit_code = 1
                    try:
                        await run_local_verifier(
                            check, tool, session_id=f"repl-darwin-{self.session_id}", checkpoint=receipts.checkpoint,
                            tool_calls=[], trace=trace,
                            make_handler=partial(self._make_repl_darwin_tool_handler, moderation=lambda: moderation),
                        )
                        exit_code = EXIT_REQUIRED_CHECK_FAILED if required_check_failed(receipts.report) else 0
                    finally:
                        if trace is not None:
                            await trace.aclose(exit_code)
            verdict = required_check_summary(receipts.report)
            return f"Required shell check {verdict}.\n\n{receipts.opening['answer']}"

    def _darwin_initial_context(self, request_guidance: str | None) -> str:
        from wairu.workspace_instructions import workspace_guidance_as_context

        guidance = self._project_snapshot.instructions
        if request_guidance:
            guidance = (
                "Wairu has already read the instruction files listed below. Apply their quoted rules to the task. "
                "Open an instruction file when the task calls for examining the file itself.\n\n"
                "The scope below is the launch directory, relative to the checkout root. "
                "Guidance source labels are checkout-relative. For local file and shell tools, use paths "
                "relative to the launch directory and use '.' for that directory itself. "
                "For a specific range of source lines, prefer a tool that can read that range when available.\n\n"
                + workspace_guidance_as_context(request_guidance)
            )
        return "\n\n".join(filter(None, (self._persona_prompt_section(), guidance)))

    async def _run_darwin_turn(
        self, message: str, manager: Any, *, route=None, listed_effort: bool = False, request_guidance: str | None = None,
        display_prompt: str | None = None, inline_images=(), background_reply=None, attached_submission=None,
        darwin_findings: dict | None = None, staged_images=(), local_followup: Followup | None = None,
        participant_guidance: dict | None = None,
    ) -> Optional[str]:
        """Drive one COMPLEX turn through Darwin with live phase updates.

        A fresh ``EnhancedAgentState`` is used per turn (each turn is its
        own goal); the Darwin run persists its episodic memory under a
        dedicated llmcore session id.  Live one-line phase/action/
        observation entries print as iterations land.

        Returns:
            The final answer, a displayable failure after cycle entry,
            or ``None`` when the cycle cannot be set up.
        """
        from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS, phase_input_limit
        from wairu.sessions.darwin_history import darwin_history_limits
        from wairu.sessions.darwin_stream import (
            DARWIN_INTERRUPTED_MESSAGE,
            DarwinStop,
            DarwinUsage,
            cognitive_cycle_of,
            record_darwin_usage,
            reflection_context_enabled,
            stream_cognitive_updates,
        )
        from wairu.sessions.journal import JournalWriter
        from wairu.sessions.trace_darwin import BREAKER_LABELS, circuit_breaker_reason

        section = self._wairu_config_section("darwin")
        # [wairu.darwin] skip_validation (default True): bypass llmcore's
        # redundant internal VALIDATE phase (wairu's handler already gates every
        # tool).  Set False to re-enable llmcore's extra safety layer on top.
        skip_validation = _as_bool(section.get("skip_validation"), default=True)
        try:
            max_iterations = max(1, int(section.get("repl_max_iterations", 10)))
        except (TypeError, ValueError):
            max_iterations = 10

        native_decision_prompt = section.get("repl_native_decision_prompt", True)
        if type(native_decision_prompt) is not bool:
            return _UnavailableReply("[wairu.darwin].repl_native_decision_prompt must be a boolean.")
        stall_synthesis = section.get("repl_synthesis_on_progress_stall", True)
        if type(stall_synthesis) is not bool:
            return _UnavailableReply("[wairu.darwin].repl_synthesis_on_progress_stall must be a boolean.")
        record_turn = section.get("repl_record_turns", self.active_engine == "darwin" and self._lite_recording)
        if type(record_turn) is not bool:
            return _UnavailableReply("[wairu.darwin].repl_record_turns must be a boolean.")
        try:
            input_limit = phase_input_limit(section)
            history_limits = darwin_history_limits(section)
        except ValueError as exc:
            return _UnavailableReply(str(exc))
        record_turn = (record_turn or self.guarded_darwin or bool(inline_images) or local_followup is not None
                       or getattr(self._ui, "requires_recorded_darwin", False) is True)
        if darwin_findings is not None and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to run a findings review.")
        if participant_guidance is not None and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to use saved participant advice.")
        if background_reply is not None and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to admit the queued answer.")
        if attached_submission is not None and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to admit the queued prompt.")
        stream_decisions = section.get("repl_stream_native_decisions", False)
        if type(stream_decisions) is not bool:
            return _UnavailableReply("[wairu.darwin].repl_stream_native_decisions must be a boolean.")
        if stream_decisions and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to use repl_stream_native_decisions.")
        if section.get("repl_share_approvals") and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to use repl_share_approvals.")
        if section.get("repl_finish_on_verified_edits") and not record_turn:
            return _UnavailableReply("Enable recorded Darwin turns to use repl_finish_on_verified_edits.")

        context = self._darwin_initial_context(request_guidance)
        tool_allow = self._darwin_tool_allow(manager)
        verifier = receipts = None
        if (command := self.required_check) and participant_guidance is None:
            from wairu.sessions.darwin_check import DarwinCompletionCheck
            from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts

            verifier = DarwinCompletionCheck(pinned_verifier_arguments(command, self.check_tail_lines))
            try:
                tool_manager, authority = self._bind_darwin_verifier(verifier, manager)
            except ValueError as exc:
                return _UnavailableReply(str(exc))
            retain = section.get("repl_record_verifier", False)
            if type(retain) is not bool:
                return _UnavailableReply("[wairu.darwin].repl_record_verifier must be a boolean.")
            if retain and not record_turn:
                receipts = DarwinVerifierReceipts(self.session_id)

        if record_turn:
            from wairu.repl.darwin_recovery import start_recorded_darwin

            try:
                return await start_recorded_darwin(
                    self, manager, prompt=message, context=context,
                    provider=route.provider if route is not None else self.provider,
                    model=route.model if route is not None else self.model,
                    effort=self.reasoning_effort if route is None else None, listed_effort=listed_effort,
                    verifier=verifier, options={
                        "max_iterations": max_iterations, "native_decision_prompt": native_decision_prompt,
                        "skip_validation": skip_validation, "synthesis_on_progress_stall": stall_synthesis,
                    },
                    display_prompt=display_prompt,
                    **({"inline_images": inline_images} if inline_images else {}),
                    **({"staged_images": staged_images} if staged_images else {}),
                    **({"background_reply": background_reply} if background_reply else {}),
                    **({"attached_submission": attached_submission} if attached_submission else {}),
                    **({"local_followup": local_followup} if local_followup else {}),
                    **({"darwin_findings": darwin_findings} if darwin_findings is not None else {}),
                    **({"participant_guidance": participant_guidance} if participant_guidance is not None else {}),
                )
            except (StaleFollowup, UnsettledTurn):
                raise
            except ValueError as exc:
                return _UnavailableReply(str(exc))

        if verifier is not None:
            context = "\n\n".join(filter(None, (context, verifier.guidance())))
        if context and getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False) is not True:
            return _UnavailableReply("Interactive Darwin requires compatible llmcore preparation for turn guidance.")
        try:
            from wairu.sessions.darwin_state import DARWIN_FOREGROUND_OPTIONS, darwin_state_option

            reflect_context = reflection_context_enabled(
                section, supported=getattr(cognitive_cycle_of(manager), "supports_initial_context_in_reflection", False) is True,
            )
            state_options = {name: True for name in DARWIN_FOREGROUND_OPTIONS if darwin_state_option(section, name)}
        except ValueError as exc:
            return _UnavailableReply(str(exc))

        try:
            from wairu.sessions.darwin_state import WairuDarwinState

            darwin_session_id = f"repl-darwin-{self.session_id}"
            state = WairuDarwinState(
                goal=message, session_id=darwin_session_id, context=context,
                **state_options,
            )
        except Exception as e:
            logger.warning(f"REPL Darwin state unavailable: {e}")
            self._darwin_unavailable = True
            return None

        note = "forced" if self.active_engine == "darwin" else "complex turn"
        if self._ui is not None:
            self._ui.system(f"[dim]{note} → darwin engine[/dim]")
        else:
            console.print(f"[dim]{note} → darwin engine[/dim]")
        final_reason: Optional[str] = None
        breaker_reason = None
        self._darwin_usage_turn = self._turn_count
        self._darwin_usage_tally.begin_turn()
        self._darwin_attempts = []
        trace = await self._open_darwin_trace()
        attempts = JournalWriter(default_journal(), str(Path.cwd().resolve()), self.session_id, DARWIN_ATTEMPTS)
        usage = DarwinUsage(self._darwin_usage_tally, trace=trace, observer_factory=self._provider_attempts.observer,
                            attempt_writer=attempts, required_check=verifier, max_phase_input_tokens=input_limit)
        self._darwin_attempts = usage.records
        trace_exit = 1

        async def verify_before_publish(update: dict[str, Any]) -> None:
            if update["is_final"] and (state.final_answer or "").strip() and verifier.report["status"] == "missing":
                if receipts is None:
                    await verifier.run(tool_manager, darwin_session_id)
                else:
                    await receipts.ready(
                        clean_assistant_text(state.final_answer.strip()), verifier.arguments, authority, turn_id=attempts.id,
                    )
                    self._recorded_notice(f"Saved Darwin verifier for session {self.session_id}.")
                    await verifier.run_recorded(
                        tool_manager, darwin_session_id, checkpoint=receipts.checkpoint, tool_calls=[],
                    )

        updates = stream_cognitive_updates(
            manager,
            agent_state=state,
            session_id=darwin_session_id,
            goal=message,
            max_iterations=max_iterations,
            provider=route.provider if route is not None else self.provider,
            model=route.model if route is not None else self.model,
            skip_validation=skip_validation,
            effort=self.reasoning_effort if route is None else None,
            listed_effort=listed_effort,
            usage=usage,
            tool_allow=tool_allow,
            native_decision_prompt=native_decision_prompt,
            synthesis_on_progress_stall=stall_synthesis,
            reflect_initial_context=reflect_context,
            history_limits=history_limits,
            before_publish=verify_before_publish if verifier is not None else None,
        )
        # The legacy cycle can act before its first update. Only pre-cycle
        # setup can establish that switching to Lite is safe.
        try:
            with self._provider_attempts.tracking(), (
                receipts.writer.claim() if receipts is not None else nullcontext()
            ):
                if receipts is not None:
                    await asyncio.to_thread(receipts.load)
                    if receipts.pending:
                        return _UnavailableReply("A Darwin verifier is pending. Use /recovery to review it.")
                async with aclosing(updates):
                    async for update in updates:
                        self._show_darwin_update(update)
                        if update.get("is_final"):
                            final_reason = update.get("termination_reason") or final_reason
                            breaker_reason = circuit_breaker_reason(update)
        except DarwinStop as stop:
            return _UnavailableReply(stop.detail)
        except Exception as e:
            logger.warning("Darwin stream interrupted (%s)", type(e).__name__)
            return _UnavailableReply(DARWIN_INTERRUPTED_MESSAGE)
        except (asyncio.CancelledError, KeyboardInterrupt):
            trace_exit = 130
            raise
        else:
            if (getattr(state, "final_answer", None) or "").strip():
                trace_exit = (
                    EXIT_REQUIRED_CHECK_FAILED if verifier is not None and required_check_failed(verifier.report) else 0
                )
        finally:
            try:
                await record_darwin_usage(
                    self._llmcore, darwin_session_id, getattr(state, "iterations", None), observed=usage
                )
            finally:
                if trace is not None:
                    await trace.aclose(trace_exit)

        # The cycle's synthesized answer lives on EnhancedAgentState.final_answer
        # — the SAME field llmcore's run() returns and the fly path reads.  The
        # streaming update's `message` is a per-iteration status line: for a
        # tool-executing final iteration it is a tool-activity ECHO
        # ("Executed web_search …"), NOT the answer.  Never surface that as the
        # reply (the historical bug: a Darwin tool turn showed the tool echo).
        answer = (getattr(state, "final_answer", None) or "").strip()
        if answer:
            if verifier is not None:
                verdict = f"Required shell check {required_check_summary(verifier.report)}."
                if required_check_failed(verifier.report):
                    return _UnavailableReply(f"{verdict}\n\n{clean_assistant_text(answer)}")
                self._recorded_notice(verdict)
            return answer

        reason = getattr(state, "termination_reason", None) or final_reason
        logger.info("Darwin turn interrupted (termination_reason=%s)", reason)
        diagnostic = DARWIN_INTERRUPTED_MESSAGE
        if breaker_reason is not None:
            diagnostic += f"\n{BREAKER_LABELS[breaker_reason]}."
        if usage.failure:
            from wairu.sessions.provider_failure import format_provider_failure

            diagnostic += f"\n{format_provider_failure(usage.failure)}"
        return _UnavailableReply(diagnostic)

    def _show_darwin_update(self, update: dict) -> None:
        if line := format_darwin_stream_line(update):
            if self._ui is not None:
                self._ui.system(line)
            else:
                console.print(line)

    def _darwin_tool_allow(self, manager, *, admitted_tools=frozenset()):
        from wairu.plugins.council_consult import COUNCIL_CONSULT_TOOL
        from wairu.plugins.patch_files import PATCH_FILES
        from wairu.sessions.dialogue_lookup import DIALOGUE_LOOKUP_TOOL
        from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS, READ_SWARM_RESULT

        allowed = getattr(self._active_persona, "tool_allow", None)
        registry = getattr(manager, "_tool_manager", None)
        unavailable = {COUNCIL_CONSULT_TOOL, "agent_swarm", DIALOGUE_LOOKUP_TOOL, PROPOSE_COUNCIL_READS} - admitted_tools
        plugins = self._plugin_registry.get_all_tools() if self._plugin_registry is not None else ()
        if READ_SWARM_RESULT not in admitted_tools and not any(tool.name == READ_SWARM_RESULT for tool in plugins):
            unavailable.add(READ_SWARM_RESULT)
        if PATCH_FILES not in admitted_tools:
            editor = getattr(self._ui, "requires_recorded_darwin", False) is True
            if editor or not any(tool.name == PATCH_FILES for tool in plugins):
                unavailable.add(PATCH_FILES)
        if unavailable and callable(names := getattr(registry, "get_tool_names", None)):
            loaded = names()
            if unavailable.intersection(loaded):
                return tuple(name for name in (loaded if allowed is None else allowed) if name not in unavailable)
        return allowed

    def _make_repl_darwin_tool_handler(self, tool_def: Any, *, private_council=None, swarm=None,
                                      coordination_replay=None, operator_interaction=False, moderation=None) -> Any:
        """llmcore ToolManager implementation for one bridged REPL tool.

        W4: a thin wrapper over the ONE
        :func:`~wairu.sessions.darwin_stream.build_darwin_tool_handler`
        pipeline (persona → pre_tool → moderation → approval → execute →
        record → post_tool).  The REPL approval strategy prompts the human
        interactively with the F3 diff-preview ``ApprovalContext``; a "no"
        raises ``PermissionError('... denied by user')``.
        """
        from wairu.sessions.darwin_stream import build_darwin_tool_handler, tool_argument_feedback_enabled

        def _persona_allow() -> Optional[list[str]]:
            persona = self._active_persona
            return getattr(persona, "tool_allow", None) if persona is not None else None

        def show_outcome(outcome: dict[str, Any]) -> None:
            self._on_tool_activity(outcome["name"], outcome, tool_outcome_status(outcome))

        return build_darwin_tool_handler(
            tool_def,
            persona_allow=_persona_allow,
            hooks=None if operator_interaction else lambda: self._hook_runner,
            moderation=moderation if moderation is not None else lambda: self._moderation_guard,
            approval=self._repl_darwin_approval_strategy,
            private_council=private_council,
            swarm=swarm,
            coordination_replay=coordination_replay,
            on_outcome=show_outcome,
            tool_argument_feedback=tool_argument_feedback_enabled(self._wairu_config_section("darwin")),
        )

    async def _repl_darwin_approval_strategy(
        self, tool_def: Any, arguments: dict[str, Any], *, coordination_review=None, coordination_decision=None,
    ) -> "MutationPreview | None":
        """Review the proposal and return the displayed preview for native edits."""
        from copy import deepcopy

        from wairu.sessions.batch_patch import PATCH_FILES, bound_patch
        from wairu.sessions.coding_receipts import local_edit
        from wairu.sessions.darwin_stream import (
            DarwinStop,
            darwin_review_path_correction,
            decide_darwin_tool_approval,
            deny_darwin_tool_approval,
            prepare_darwin_file_approval,
            prepare_darwin_shell_approval,
        )
        from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS, bind_mutation_revision

        native_edit = local_edit(tool_def)
        editor = getattr(self._ui, "requires_recorded_darwin", False) is True
        batch = bound_patch(tool_def) if tool_def.name == PATCH_FILES else None
        if editor and (tool_def.name in MUTATING_FILE_TOOLS or tool_def.name == PATCH_FILES) and not (native_edit or batch):
            raise PermissionError("Use a native file tool for the recorded Darwin editor buffer check.")

        context = None if coordination_review is not None else await asyncio.to_thread(
            self._darwin_approval_context, tool_def, arguments,
        )
        preview = None
        saved = None
        if coordination_review is not None:
            from wairu.sessions.tool_dispatch import ApprovalContext

            context = ApprovalContext(tool_def.name, str(tool_def.risk_level),
                                      review_arguments=coordination_review)
            saved = coordination_decision
        elif batch is not None:
            from wairu.sessions.tool_dispatch import ApprovalContext

            try:
                _, preview = await asyncio.to_thread(batch.prepare, arguments)
            except (ValueError, OSError) as exc:
                await prepare_darwin_file_approval(tool_def.name, arguments, None)
                raise PermissionError(str(exc)) from exc
            context = ApprovalContext(tool_def.name, str(tool_def.risk_level), preview=preview)
            saved = await prepare_darwin_file_approval(tool_def.name, arguments, preview)
        elif native_edit:
            preview = context.preview if context is not None else None
            if preview is None or preview.error or preview.proposed_revision is None:
                await prepare_darwin_file_approval(tool_def.name, arguments, None)
                detail = preview.error if preview and preview.error else "target or revision unavailable"
                raise PermissionError(f"Could not prepare the file edit for review: {detail}")
            try:
                bind_mutation_revision(arguments, preview)
            except ValueError as exc:
                await prepare_darwin_file_approval(tool_def.name, arguments, None)
                raise PermissionError(str(exc)) from exc
            saved = await prepare_darwin_file_approval(tool_def.name, arguments, preview)
            if (requested := darwin_review_path_correction()) is not None:
                context.review_arguments = {**arguments, "requested_path": requested}
        elif tool_def.name == "run_command":
            saved, review = await prepare_darwin_shell_approval(tool_def, arguments)
            if review is not None:
                from wairu.sessions.tool_dispatch import ApprovalContext

                if context is None:
                    context = ApprovalContext(tool_def.name, str(tool_def.risk_level))
                context.review_arguments = review
        if saved == "denied":
            raise PermissionError(f"Tool '{tool_def.name}' was denied at the saved approval")
        if saved != "approved":
            displayed = deepcopy(arguments)

            async def prompt():
                approved = await self._repl_approve_tool(tool_def, displayed, context)
                if approved and contract_digest(displayed) != contract_digest(arguments):
                    raise PermissionError(f"Tool '{tool_def.name}' arguments changed during review")
                return approved

            if not await decide_darwin_tool_approval(prompt, recorded=saved is not None):
                if saved is not None:
                    await deny_darwin_tool_approval(tool_def.name, arguments)
                raise PermissionError(f"Tool '{tool_def.name}' denied by user")
        if editor and preview is not None and not self._ui.requires_editor_edit_handoff:
            problem = (await self._ui.check_editor_patch(preview.files, "before") if batch is not None
                       else await self._ui.check_editor_buffer(preview))
            if problem:
                raise DarwinStop("approval_changed", problem)
        return preview

    def _darwin_approval_context(self, tool_def: Any, arguments: dict) -> Optional[Any]:
        """``ApprovalContext`` with the F3 diff preview for mutating tools."""
        try:
            from wairu.sessions.mutation_preview import compute_mutation_preview
            from wairu.sessions.tool_dispatch import ApprovalContext

            return ApprovalContext(
                tool_name=str(tool_def.name),
                risk_level=str(getattr(tool_def, "risk_level", "unknown")),
                preview=compute_mutation_preview(str(tool_def.name), arguments, definition=tool_def),
            )
        except Exception as e:
            logger.debug(f"Darwin approval context skipped: {e}")
            return None

    def _usage_tally(self) -> Optional[Any]:
        """The dispatcher's session :class:`UsageTally`, or ``None`` (F12)."""
        tally = getattr(self._tool_dispatcher, "usage_tally", None)
        return tally if isinstance(tally, UsageTally) else None

    def _show_usage_footer(self) -> None:
        """Print the dim one-line token/cost footer for this turn (F12).

        Suppressed entirely when no metered usage exists (plain-chat
        fallback, or an llmcore without usage introspection) — the footer
        must never be zero-value noise.  Also folds this turn's metered
        tokens into the persisted ``tokens_used`` counter and emits any
        newly crossed ``[wairu.budget]`` warning (once per threshold).
        """
        try:
            from wairu.sessions.usage import format_usage_footer

            tally = self._darwin_usage_tally if self._darwin_usage_turn == self._turn_count else self._usage_tally()
            if tally is None:
                return
            self._tokens_used += tally.turn_total_tokens
            footer = format_usage_footer(tally, self._turn_count)
            if self._ui is not None:
                if footer:
                    self._ui.usage(footer)
                if self._budget_watcher is not None:
                    for message in self._budget_watcher.check(tally):
                        self._ui.system(f"[yellow]⚠ {message}[/yellow]")
                return
            if footer:
                console.print(f"[dim]{footer}[/dim]")
            if self._budget_watcher is not None:
                for message in self._budget_watcher.check(tally):
                    console.print(f"[yellow]⚠ {message}[/yellow]")
        except Exception as e:
            logger.debug(f"Usage footer skipped: {e}")

    def _wairu_config_section(self, name: str) -> dict[str, Any]:
        """Return a nested ``[wairu.<name>]`` config section (missing → ``{}``)."""
        if not isinstance(self._config, dict):
            return {}
        wairu_section = self._config.get("wairu", {})
        if not isinstance(wairu_section, dict):
            return {}
        section = wairu_section.get(name, {})
        return section if isinstance(section, dict) else {}

    @property
    def tool_round_limit(self) -> int:
        if self._tool_round_limit is not None:
            return self._tool_round_limit
        return max_tool_rounds_from_config(self._wairu_config_section("protocol"), recorded=self._record_coding_turns)

    def set_tool_round_limit(self, limit: int | None) -> None:
        settings = self._wairu_config_section("protocol") if limit is None else {"max_tool_rounds": limit}
        rounds = max_tool_rounds_from_config(settings, recorded=self._record_coding_turns)
        if self._should_reserve_check_round(rounds):
            self._reserved_check_fields(rounds)
        self._tool_round_limit = limit
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.max_tool_rounds = rounds

    @property
    def tool_schema_budget(self) -> int:
        return tool_schema_budget_from_config(
            self._wairu_config_section("protocol"), override=self._tool_schema_budget_override,
        )

    def set_tool_schema_budget(self, limit: int | None) -> None:
        protocol = self._wairu_config_section("protocol")
        budget = tool_schema_budget_from_config(protocol, override=limit)
        self._tool_schema_budget_override = limit
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.tool_schema_budget = budget
            self._tool_dispatcher.coding_loop = self._record_coding_turns or coding_loop_from_config(
                protocol, schema_budget=budget,
            )

    def _reserved_check_fields(self, rounds: int) -> dict:
        if rounds < 2:
            raise ValueError("A reserved check needs at least two tool rounds. Use /tools limit to raise the cap or /verify unreserve.")
        return reserved_check_fields(
            self._wairu_config_section("protocol"), rounds, self.required_check,
            required_edit_paths=self._required_edit_paths or (),
        )

    def draft_editor_command(self):
        return self._wairu_config_section("editor").get("command")

    def draft_file_roots(self):
        from wairu.plugins.registry import workspace_plugin_config

        files = workspace_plugin_config(self._wairu_config_section("plugins")).get("files", {})
        roots = files.get("allowed_dirs", ())
        if not isinstance(roots, (list, tuple)) or not all(isinstance(root, str) and root for root in roots):
            raise ValueError("File roots must be a list of directories in the Wairu configuration")
        return tuple(roots)

    async def prepare_dictation(self, arguments: str) -> str:
        """Prepare an editable prompt from a workspace recording and existing text."""
        from wairu.host.job_access import plain_output
        from wairu.repl.command_input import split_path_argument

        filename, _, existing = arguments.partition("\n")
        path, extra = split_path_argument(filename)
        if not path or extra or not path.isprintable():
            raise ValueError("Use /dictate PATH. Quote a path containing spaces")
        text = plain_output(await self.transcribe_draft_audio(Path(path))).strip()
        if not text:
            raise ValueError("The recording produced no transcript")
        draft = f"{existing}\n\n{text}" if existing else text
        if draft.lstrip().startswith(("/", "!", "@")):
            return f"Transcript\n\n{draft}"
        return draft

    async def transcribe_draft_audio(self, source: Path) -> str:
        from wairu.plugins.builtin.media import MediaPlugin
        from wairu.repl.source_quotes import resolve_draft_path
        from wairu.sessions.journal import JournalWriter, default_journal
        from wairu.sessions.speech_usage import DICTATION_USAGE
        from wairu.workspace_instructions import instruction_scope

        registry = self._plugin_registry
        plugin = registry.get("media") if registry and registry.is_enabled("media") else None
        if not isinstance(plugin, MediaPlugin):
            raise ValueError("The media plugin is unavailable in this session")
        directory = Path.cwd().resolve()
        workspace, _ = instruction_scope(directory)
        allowed = tuple(directory / Path(root).expanduser() for root in self.draft_file_roots())
        path, _ = await asyncio.to_thread(resolve_draft_path, workspace, directory, allowed, source)
        usage = JournalWriter(default_journal(), str(directory), self.session_id, DICTATION_USAGE)
        return await plugin.transcribe_draft(path, usage=usage)

    def _build_budget_watcher(self) -> Optional[Any]:
        """Build the ``[wairu.budget]`` watcher (F12); ``None`` = disabled.

        Both thresholds default to 0 = off, so sessions without explicit
        budget config never warn.  Best-effort — any failure degrades to
        no watcher.
        """
        try:
            from wairu.sessions.usage import build_budget_watcher

            section: Any = {}
            if isinstance(self._config, dict):
                wairu_section = self._config.get("wairu", {})
                if isinstance(wairu_section, dict):
                    section = wairu_section.get("budget", {})
            return build_budget_watcher(section)
        except Exception as e:
            logger.debug(f"Budget config skipped: {e}")
            return None

    async def _init_hooks(self) -> None:
        """Build the ``[wairu.hooks]`` runner and fire ``session_start`` (F3).

        Hooks are disabled by default (missing/empty section → no runner).
        ``session_start`` fires at most once per session; hook failures are
        logged, never fatal.
        """
        try:
            from wairu.sessions.hooks import build_hook_runner

            section: Any = {}
            if isinstance(self._config, dict):
                wairu_section = self._config.get("wairu", {})
                if isinstance(wairu_section, dict):
                    section = wairu_section.get("hooks", {})
            self._hook_runner = build_hook_runner(section, provider_config=self._config)
            if self._hook_runner is not None:
                self._hook_runner.protect_provider_keys(getattr(getattr(self, "_llmcore", None), "config", None))
        except Exception as e:
            logger.warning(f"Hook config skipped: {e}")
            self._hook_runner = None
        if self._hook_runner is not None and not self._session_start_hook_fired:
            self._session_start_hook_fired = True
            await asyncio.to_thread(self._hook_runner.run_session_start, self.session_id)

    def _build_router(self) -> Optional[Any]:
        """Build the F5 smart router from ``[wairu.router]``/``[wairu.model_tiers]``.

        Disabled by default (config gate).  An explicitly pinned CLI
        provider or model always wins: the router starts disabled regardless
        of config, unless the user opted in with ``--model auto``
        (``router_enabled=True``).  Best-effort — any failure degrades to no
        router.
        """
        try:
            from wairu.router import build_router

            enabled_override = self._router_enabled_override
            if self._explicit_model and enabled_override is None:
                # Never route over an explicit --provider/--model (config
                # can't re-enable; the /model auto command still can, as an
                # explicit user act).
                enabled_override = False
                logger.debug("Smart router disabled: explicit --provider/--model was passed")
            return build_router(self._config, enabled_override=enabled_override)
        except Exception as e:
            logger.debug(f"Smart router unavailable: {e}")
            return None

    def _apply_initial_persona(self) -> None:
        """Resolve + apply the CLI ``--persona`` or ``[wairu.persona]`` default (F7).

        Off by default (both empty).  An explicit ``--persona`` that fails to
        resolve prints a visible warning; a bad config default degrades
        quietly.  Never fatal — the session continues with no persona.
        """
        try:
            from wairu.personas import default_persona_name

            name = (self._persona_cli or "").strip() or default_persona_name(self._config)
        except Exception as e:
            logger.debug(f"Persona default resolution skipped: {e}")
            return
        if not name:
            return
        explicit = bool((self._persona_cli or "").strip())
        try:
            self.use_persona(name)
        except Exception as e:
            if explicit and not self._staging_profile_reload:
                console.print(f"[yellow]Persona '{name}' unavailable: {e}[/yellow]")
            else:
                logger.debug(f"Default persona '{name}' unavailable: {e}")

    def use_persona(self, name: str) -> Any:
        """Resolve ``name`` and apply it as the active persona (F7).

        Applies immediately: the prompt overlay is queued for the next turn,
        the dispatcher tool allowlist is set, and the router tier override is
        installed.  Returns the resolved :class:`~wairu.personas.PersonaProfile`.

        Raises:
            PersonaError: When ``name`` cannot be resolved (caller renders it).
        """
        from wairu.personas import resolve_persona

        profile = resolve_persona(name, self._config)
        self._active_persona = profile
        self._persona_overlay_pending = True
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.set_tool_allowlist(profile.tool_allow)
        if self._router is not None:
            self._router.set_tier_override(profile.tier)
        return profile

    def clear_persona(self) -> None:
        """Deactivate the current persona, restoring default behavior (F7)."""
        self._active_persona = None
        self._persona_overlay_pending = False
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.set_tool_allowlist(None)
        if self._router is not None:
            self._router.set_tier_override(None)

    @property
    def active_persona(self) -> Any:
        """The active :class:`~wairu.personas.PersonaProfile`, or ``None`` (F7)."""
        return self._active_persona

    def _persona_prompt_section(self) -> str:
        """Render the active persona's prompt overlay (F7); ``""`` when none."""
        if self._active_persona is None:
            return ""
        try:
            from wairu.personas import render_persona_prompt_section

            return render_persona_prompt_section(self._active_persona)
        except Exception as e:
            logger.debug(f"Persona overlay render skipped: {e}")
            return ""

    def _with_pending_persona(self, message):
        if (self._persona_overlay_pending and self._active_persona is not None
                and getattr(self._tool_dispatcher, "system_message_sent", False)):
            if section := self._persona_prompt_section():
                return f"{section}\n\n{message}"
        return message

    def _maybe_route(self, message: str, *, announce: bool = True, require_vision: bool = False) -> Optional[Any]:
        """Route one turn via the F5 smart router (``None`` = default model).

        Returns a :class:`~wairu.router.RouteDecision` only when the router
        is enabled, classification succeeded, the suggested tier is
        configured, AND the target differs from the current provider/model.
        Image drafts skip incompatible automatic tiers. Persona tier overrides
        retain their authority and are checked at admission.
        Prints the subtle one-line routing note when a decision applies.
        """
        if self._router is None or self.recorded_pool_name:
            return None
        try:
            decision = self._router.route(message)
        except Exception as e:
            logger.debug(f"Routing failed — using default model: {e}")
            return None
        if decision is None:
            return None
        if (decision.provider, decision.model) == (self.provider, self.model):
            return None  # already on the tier's model — nothing to do
        if require_vision and decision.complexity != "persona" and self._llmcore is not None:
            from wairu.sessions.handoff_images import VisionRouteUnavailable, require_vision_model

            try:
                require_vision_model(self._llmcore, decision.provider, decision.model)
            except VisionRouteUnavailable:
                return None
        if announce:
            console.print(f"[dim]{decision.note}[/dim]")
        return decision

    def _build_project_context_block(self) -> str:
        """Load the session's project context and informational git state.

        Scoped instruction files are captured at turn admission.
        With scoping disabled, the legacy context file is read at startup.
        """
        try:
            self._project_snapshot = capture_project_context(
                config=self._wairu_config_section("project"),
                include_context_file=not self._scoped_instructions(),
            )
            return self._project_snapshot.prompt
        except Exception as e:
            logger.debug(f"Project context skipped: {e}")
            return ""

    async def _build_long_term_memory_block(self, user_message: str) -> str:
        """Recall long-term memories relevant to this turn (F6).

        Empty string (nothing injected) unless ``[wairu.memory] long_term``
        is enabled, the memory plugin built its service, AND the search
        returned results.  Failures degrade silently — recall must never
        break a turn.
        """
        self._last_memory_recall = None
        try:
            from wairu.long_term_memory import (
                long_term_memory_from_registry,
                prepare_turn_recall,
            )

            memory = await long_term_memory_from_registry(self._plugin_registry)
            if memory is None:
                return ""
            block, self._last_memory_recall = await prepare_turn_recall(memory, user_message)
            return block
        except Exception as e:
            logger.debug(f"Long-term memory recall skipped: {e}")
            return ""

    def _require_grimoire_runtime(self) -> Any:
        """The session's Grimoire runtime, lazily bundled-only if unset.

        ``_load_config`` builds the configured runtime (fail-loud, may
        include the user overlay); components exercised without a full
        ``initialize()`` (direct-call tests) fall back to the process-wide
        bundled-only runtime so prompts still come from the pack.
        """
        if self._grimoire_runtime is None:
            from wairu.integrations.grimoire_runtime import bundled_runtime

            self._grimoire_runtime = bundled_runtime()
        return self._grimoire_runtime

    def _build_repl_system_prompt(self, memory_block: str = "") -> str:
        """Build the interactive system prompt and tool-use guidance.

        The base text is the ``wairu/repl/system`` spell (W2 — a user
        overlay can override it). The persona, project, memory and tool
        sections are composed by the session.

        Args:
            memory_block: Optional pre-rendered "Long-term memory" section
                for this turn (F6); empty string injects nothing.
        """
        runtime = self._require_grimoire_runtime()
        prompt = runtime.render_system("wairu/repl/system")
        # F7: active persona overlay (system_prompt / grimoire spell).  The
        # REPL renders text personas only — grimoire spells degrade to
        # system_prompt/none (grimoire is a fly-manager feature).
        persona_section = self._persona_prompt_section()
        if persona_section:
            prompt = f"{prompt}\n\n{persona_section}"
        # F3: project context (WAIRU.md), loaded once at session start.
        if self._project_context_block:
            prompt = f"{prompt}\n\n{self._project_context_block}"
        # F6: long-term memories recalled for this turn.
        if memory_block:
            prompt = f"{prompt}\n\n{memory_block}"
        if self._plugin_registry is not None:
            try:
                from wairu.plugins.registry import format_tools_for_prompt

                native = (self._tool_dispatcher is not None
                          and self._tool_dispatcher.supports_native_tool_feedback())
                tools = [] if native and not self.tool_round_limit else self._plugin_registry.get_all_tools()
                block = format_tools_for_prompt(tools, native_runtime=runtime if native else None)
                if block:
                    prompt = f"{prompt}\n\n{block}"
            except Exception as e:
                logger.debug(f"REPL tool-prompt build failed: {e}")
        return prompt

    def _format_llm_error(
        self, err: Exception, attempt: ProviderAttempt | None, *, provider: str | None = None,
    ) -> str:
        detail = provider_failure(err, attempt, provider or self.provider)
        return detail or "The request to the model failed. Use /status to inspect the current route and provider attempt."

    async def _simple_response(self, message: str) -> str:
        """
        Stub reply used only when *no* language model is configured.

        Reached exclusively when neither a ToolDispatcher nor an LLMCore
        instance is available (llmcore missing or it failed to initialise) —
        a real provider/chat error is surfaced by :meth:`_format_llm_error`
        instead, never by this method.
        """
        return (
            "⚠  No language model is configured, so Wairu can't answer.\n\n"
            f"(You said: '{message}'.)\n\n"
            "Use /provider to choose a provider or /model INSTANCE:MODEL to switch directly. "
            "Use /auth to check available key sources."
        )

    async def cleanup(self, *, discard=False) -> None:
        """
        Clean up session resources.

        Saves session state, closes LLMCore connection, and releases resources.
        """
        logger.info(f"Cleaning up session: {self.session_id}")

        if self._title_task is not None:
            self._title_task.cancel()
            await asyncio.gather(self._title_task, return_exceptions=True)
            self._title_task = None
        if self._goal_driver is not None:
            await self._goal_driver.close()
            self._goal_driver = None
        if self._swarm is not None:
            await self._swarm.stop_peer_wakes()

        if not discard:
            await self._save_session()
            # Capture episode before shutting down the memory plugin.
            if (not (self.fresh_conversation and self.fresh_conversation.reloading)
                    and not plan_pin(await self._session_plan())):
                await self._capture_episode()

        # Disconnect MCP servers (F1) and release Grimoire rune sources (F8)
        for source in (*self._mcp_sources, *getattr(self, "_grimoire_sources", [])):
            try:
                await source.close()
            except Exception as e:
                logger.debug(f"Error closing tool source {source!r}: {e}")
        self._mcp_sources = []
        self._grimoire_sources = []
        self._grimoire = None
        self._grimoire_procedural_selector = None

        # Shut down plugins (notify + release resources)
        self._tool_dispatcher = None
        if self._plugin_registry is not None:
            try:
                await self._plugin_registry.notify_session_end(self.session_id)
                await self._plugin_registry.shutdown()
            except Exception as e:
                logger.debug(f"Error shutting down REPL PluginRegistry: {e}")
            self._plugin_registry = None

        # Close LLMCore (releases provider connections, storage handles)
        if self._llmcore is not None:
            try:
                await self._llmcore.close()
            except AttributeError as e:
                # Suppress Google genai cleanup errors (upstream bug)
                # "BaseApiClient object has no attribute '_async_httpx_client'"
                if "_async_httpx_client" not in str(e):
                    logger.debug(f"Attribute error during LLMCore cleanup: {e}")
            except Exception as e:
                logger.debug(f"Error closing LLMCore (safe to ignore): {e}")
            self._llmcore = None

        if self._owns_provider_keys:
            self._session_provider_keys.clear()
        self._running = False
        self._initialized = False

    async def _capture_episode(self) -> None:
        """Store ONE episodic memory summarizing this session (F6).

        Structured concatenation only (no LLM summarization in the MVP):
        first user message as the goal, last assistant response as the
        outcome snippet, plus tools used and turn count.  Fires at most
        once; every failure degrades silently (long-term memory must never
        break session teardown).
        """
        if self._episode_captured:
            return
        self._episode_captured = True
        try:
            from wairu.long_term_memory import capture_episode, long_term_memory_from_registry

            memory = await long_term_memory_from_registry(self._plugin_registry)
            if memory is None:
                return
            goal = next(
                (t["content"] for t in self._transcript if t.get("role") == "user"),
                "",
            )
            outcome = next(
                (
                    t["content"]
                    for t in reversed(self._transcript)
                    if t.get("role") == "assistant" and t.get("kind") != "tool_text"
                ),
                "",
            )
            stored = await capture_episode(
                memory,
                goal=goal,
                outcome=outcome,
                tools_used=sorted(self._tools_used),
                session_id=self.session_id,
                turn_count=self._turn_count,
            )
            if stored:
                logger.info("Stored episodic memory for session %s", self.session_id)
        except Exception as e:
            logger.debug(f"Episodic memory capture skipped: {e}")

    def get_history_path(self) -> Path:
        """Get the path to the history file."""
        return self._history_file

    def get_transcript(self) -> list[dict[str, Any]]:
        """Get the conversation transcript as ``{role, content, timestamp}`` dicts.

        Restored rows use recorded prompts and replies at verified model
        history boundaries, followed by turns from the current run.
        """
        return list(self._transcript)

    async def conversation_title(self) -> str | None:
        """Show the title from the current workspace, then the displayed opening message."""
        from wairu.sessions.session_history import read_session_title, show_session

        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if title := await asyncio.to_thread(read_session_title, journal, workspace, self.session_id):
            return title
        if self._record_coding_turns:
            try:
                view = await asyncio.to_thread(show_session, journal, workspace, self.session_id, limit=0)
            except ValueError:
                pass
            else:
                return view["title"]
        for row in self._transcript:
            if row.get("role") == "user" and row.get("kind") != "steering":
                return " ".join(row["content"].split())[:100]
        return None

    def _record_turn(self, role: str, content: str, *, kind: str | None = None) -> None:
        """Append a conversation turn to the in-memory transcript."""
        if isinstance(content, _UnavailableReply):
            kind = "diagnostic"
        self._transcript.append(
            {
                "role": role,
                "content": content,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **({"kind": kind} if kind is not None else {}),
            }
        )

    def get_session_info(self) -> dict:
        """Get session information for status display."""
        effective_provider = self.provider
        effective_model = self.model

        if not (effective_provider and effective_model) and self._config:
            wairu_config = self._config.get("wairu", {})
            llmcore_config = self._config.get("llmcore", {})
            effective_provider = (
                effective_provider or wairu_config.get("default_provider") or llmcore_config.get("default_provider")
            )
            effective_model = (
                effective_model or wairu_config.get("default_model") or llmcore_config.get("default_model")
            )

        # A provider can supply its model without a top-level default_model.
        # Read the initialized adapter so status agrees with normal dispatch.
        if not self.recorded_pool_name and not effective_model and effective_provider:
            if callable(get_provider := getattr(self._llmcore, "get_provider", None)):
                from llmcore.exceptions import ConfigError

                with suppress(ConfigError, KeyError):
                    default_model = getattr(get_provider(effective_provider), "default_model", None)
                    if isinstance(default_model, str) and default_model.strip():
                        effective_model = default_model

        return {
            "session_id": self.session_id,
            "llmcore_session_id": self.llmcore_session_id,
            "turn_count": self._turn_count,
            "tokens_used": self._tokens_used,
            "provider": "pool" if self.recorded_pool_name else effective_provider or "default",
            "model": self.recorded_pool_name or effective_model or "default",
            "effort": self.reasoning_effort,
            "engine": self.active_engine,
        }

    # Private helper methods

    async def _load_config(self) -> None:
        """
        Load configuration via LLMCore.

        LLMCore handles all configuration loading internally via confy,
        supporting multiple sources (defaults, files, environment variables).
        """
        # First, load the effective wairu config for session info and the
        # [wairu.hooks]/[wairu.router]/[wairu.budget]/... feature seams.
        # Mirrors AutonomousSession._load_runtime_config: packaged defaults
        # overlaid with the explicit --config file, or with the user config
        # (~/.config/wairu/config.toml — created by `wairu init`) when no
        # --config was given, so the REPL honors the same settings as fly.
        self._config_snapshot = await asyncio.to_thread(self._read_effective_config)
        self._config = self._config_snapshot.values

        # W0: build the shared Grimoire control plane BEFORE llmcore so the
        # composed instance can be handed to LLMCore.create.  Deliberately
        # outside the try below (fail-loud): a broken [wairu.grimoire] user
        # overlay must abort REPL startup with an error naming the spell and
        # layer, never degrade to hardcoded prompts (there are none left).
        from wairu.integrations.grimoire_runtime import build_grimoire_runtime

        self._grimoire_runtime = await asyncio.to_thread(
            build_grimoire_runtime, self._wairu_config_section("grimoire")
        )

        if self._restore_session_route and await self._apply_session_route():
            return

        if self._startup_route is not None:
            from wairu.repl.startup_route import apply_startup_route

            reason = await apply_startup_route(self, self._startup_route)
            if reason is None:
                source = (self.route_sources.get("provider", "named launch route") if self._startup_route_is_explicit
                          else "saved startup route")
                self.route_sources.update(dict.fromkeys(("provider", "model", "effort"), source))
                return
            self._unavailable_saved_route = self._startup_route
            if self._startup_route_is_explicit:
                self.startup_route_notice = f"Could not use the requested launch route. {reason}"
                return
            self.startup_route_notice = f"Using the configured startup route. {reason}"

        if self._launch_effort is not None or self._launch_provider_default:
            from wairu.repl.startup_route import apply_exact_launch_route

            if self.provider:
                problem = await apply_exact_launch_route(self, self.provider, self.model, self._launch_effort)
                if problem:
                    self._unavailable_launch_route = (self.provider, self.model, self._launch_effort)
                elif self._launch_provider_default and self.reasoning_effort is not None:
                    self.route_sources["effort"] = "provider default selection"
            else:
                problem = "Choose a provider with --provider or /model."
            if problem:
                self.startup_route_notice = f"Could not use the requested launch route. {problem}"
            return

        try:
            resume = self._resume_coding_turn
            # A route chosen after startup can differ from the client's default.
            # The original defaults are part of the resend's configuration pin.
            bootstrap = resume.opened.get("llmcore_bootstrap") if resume is not None else None
            if bootstrap is None:
                bootstrap = {"provider": self.provider, "model": self.model}
            if self._record_coding_turns and self._requested_session:
                from wairu.credentials import format_missing_provider_credential
                from wairu.repl.recovery import missing_terminal_answer_credential

                if requirement := await missing_terminal_answer_credential(self):
                    self.startup_route_notice = format_missing_provider_credential(requirement)
                    self.startup_credential_missing = True
                    return
            self._llmcore = await self._build_route_client(bootstrap["provider"], bootstrap["model"])
            logger.info("LLMCore initialized with configuration")

        except ImportError:
            logger.warning("llmcore or one of its dependencies is unavailable")
            self.startup_route_notice = "Could not load llmcore. Check the Wairu installation."
            self._llmcore = None
        except Exception as e:
            from wairu.credentials import provider_dependency_failure
            from wairu.provider_status import provider_startup_issue

            logger.warning("Failed to initialize LLMCore (%s)", type(e).__name__)
            self._llmcore = None
            self.startup_provider_dependency = provider_dependency_failure(e)
            issue = await asyncio.to_thread(provider_startup_issue, self, bootstrap["provider"], e)
            self.startup_route_notice = " ".join(filter(None, (self.startup_route_notice, issue)))

    async def _apply_session_route(self) -> bool:
        from wairu.repl.startup_route import apply_startup_route, read_session_route

        if await self._pending_recorded_turn():
            return False
        try:
            saved = await asyncio.to_thread(
                read_session_route, self.config_path, str(Path.cwd().resolve()), self.session_id,
            )
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error):
            self.startup_route_notice = "Could not read the saved conversation route. Choose a route with /model."
            return True
        if saved is None:
            return False
        if saved.selected is None:
            self._router_enabled_override = saved.automatic
            self.manual_route = False
            self.reasoning_effort = None
            self.listed_effort_required = False
            return False
        problem = await apply_startup_route(self, saved.selected)
        if problem:
            self._unavailable_saved_route = saved.selected
            route = saved.selected.choice
            self.provider, self.model = route.provider, route.model
            self.route_sources.update(provider="saved conversation route (unavailable)",
                                      model="saved conversation route (unavailable)")
            self.startup_route_notice = f"Could not restore the conversation route. {problem} Choose a route with /model."
        else:
            self.route_sources.update(dict.fromkeys(("provider", "model", "effort"), "saved conversation route"))
        return True

    async def remember_route(self, choice=None, *, automatic: bool | None = None, previous=None) -> None:
        """Keep an operator's route choice with this conversation and configuration profile."""
        from wairu.credentials import CredentialError, launch_key_destination
        from wairu.repl.model_catalog import provider_config_scope
        from wairu.repl.startup_route import SessionRoute, StartupRoute, write_session_route

        if choice is None:
            selection = SessionRoute(automatic=automatic)
        else:
            scope = provider_config_scope(self._llmcore, choice.provider)
            if scope is None:
                return
            destination = None
            with suppress(CredentialError):
                destination = launch_key_destination(self._llmcore.config, choice.provider)
            selection = SessionRoute(StartupRoute(choice, scope, self.listed_effort_required),
                                     credential_destination=destination)
        try:
            await asyncio.to_thread(
                write_session_route, self.config_path, str(Path.cwd().resolve()), self.session_id, selection,
                previous=previous,
            )
        except (OSError, ValueError, sqlite3.Error):
            self._recorded_notice("Route changed for this launch. Could not save the conversation route.")

    async def remember_worker_route(self, choice=None, *, pinned=None) -> None:
        from wairu.repl.model_catalog import provider_config_scope
        from wairu.repl.startup_route import StartupRoute

        selection = None
        if choice is not None:
            scope = provider_config_scope(self._llmcore, choice.provider)
            if scope is None:
                raise ValueError("Choose a configured provider before saving the worker default.")
            selection = StartupRoute(choice, scope)
        async def save():
            await self._save_worker_route(selection)
            self._worker_route_preference = selection
            self.worker_route = pinned.grant if pinned is not None else None
            if self._swarm is not None and (pinned is None or self._swarm.enabled):
                self._swarm.worker_default = pinned

        task = asyncio.create_task(save())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(ValueError):
                await task
            raise

    async def _save_worker_route(self, selection: "StartupRoute | None") -> None:
        from wairu.repl.startup_route import write_worker_route

        try:
            await asyncio.to_thread(
                write_worker_route, self.config_path, str(Path.cwd().resolve()), self.session_id, selection,
            )
        except (OSError, sqlite3.Error, ValueError):
            raise ValueError("Could not save the conversation's worker route.") from None

    async def restore_worker_route(self, inherited: "StartupRoute | None" = None) -> None:
        from wairu.repl.model_catalog import session_provider_scope
        from wairu.repl.startup_route import read_worker_route
        from wairu.sessions.swarm_routes import worker_grant

        try:
            selection = inherited or await asyncio.to_thread(
                read_worker_route, self.config_path, str(Path.cwd().resolve()), self.session_id,
            )
            if selection is None:
                return
            route = selection.choice
            scope = await asyncio.to_thread(session_provider_scope, self, route.provider)
            if scope == selection.scope:
                grant = worker_grant(route.provider, route.model, route.effort)
                if inherited is not None:
                    await self._save_worker_route(selection)
                self._worker_route_preference = selection
                self.worker_route = grant
                return
            notice = "The saved worker provider configuration changed. Choose it again with /secondary-model."
        except (ImportError, OSError, KeyError, TypeError, ValueError, sqlite3.Error):
            notice = "Could not restore the saved worker route. Choose a route with /secondary-model."
        self.startup_route_notice = " ".join(filter(None, (self.startup_route_notice, notice)))

    async def _build_route_client(
        self, provider: str | None, model: str | None, *, require_default_provider: bool = True,
    ) -> Any:
        """Build a candidate client with the same configuration as session startup."""
        from llmcore.api import LLMCore

        from wairu.config import llmcore_config_path
        from wairu.credentials import (
            check_selected_provider_key,
            isolated_launch_options,
            llmcore_credential_options,
            mark_private_provider_credentials,
            require_launch_provider_key,
        )

        overrides = {
            f"llmcore.default_{key}": value
            for key, value in (("provider", provider), ("model", model)) if value
        }
        dotenv_options = {}
        if self._session_provider_keys.isolated_launch:
            dotenv_options = isolated_launch_options(LLMCore.create)
            overrides["llmcore.provider_warm_up_enabled"] = False
        elif self._staging_profile_reload:
            dotenv_options = {"load_dotenv_file": False}
        if not require_default_provider:
            overrides.update({"llmcore.provider_warm_up_enabled": False, "llmcore.embedding_warm_up_enabled": False})
        bindings = {}
        credentials = llmcore_credential_options(
            LLMCore.create, session_keys=self._session_provider_keys, resolved_bindings=bindings,
        )
        pool_options = {}
        if ((not require_default_provider or (self.recorded_pool_name and self.active_engine == "lite"))
                and getattr(LLMCore, "supports_optional_default_provider", False) is True):
            pool_options["require_default_provider"] = False
        client = await LLMCore.create(
            config_file_path=llmcore_config_path(self.config_path),
            config_overrides=overrides or None,
            **self._grimoire_runtime.llmcore_options(),
            **credentials,
            **dotenv_options,
            **pool_options,
        )
        if self._launch_key_provider is not None:
            await require_launch_provider_key(
                client, self._launch_key_provider, self._session_provider_keys, bindings,
            )
            self._launch_key_provider = None
        mark_private_provider_credentials(client, bindings)
        client._wairu_tracks_private_credentials = bool(credentials)
        client._wairu_launch_config_overrides = overrides.copy()
        return await check_selected_provider_key(
            client, provider, require_default_provider=require_default_provider and not pool_options,
        )

    async def _ensure_provider_ready(self, provider: str) -> bool:
        """Open one missing client or upgrade its unauthenticated placeholder."""
        from llmcore.api import LLMCore

        from wairu.credentials import (
            compatible_provider_needs_key,
            llmcore_credential_options,
            load_compatible_provider_key,
            mark_private_provider_credentials,
        )

        client = self._llmcore
        if client is None:
            return False
        bindings = {}
        resolver = llmcore_credential_options(
            LLMCore.create, session_keys=self._session_provider_keys, resolved_bindings=bindings,
        ).get("provider_api_key_resolver")
        if provider in client.get_available_providers() and compatible_provider_needs_key(client.get_provider(provider)):
            loaded = await load_compatible_provider_key(client, provider, resolver)
        elif callable(ensure_async := getattr(client, "ensure_configured_provider_async", None)):
            loaded = await ensure_async(provider, api_key_resolver=resolver)
        elif callable(ensure := getattr(client, "ensure_configured_provider", None)):
            loaded = ensure(provider, api_key_resolver=resolver)
        else:
            return False
        if client is not self._llmcore:
            return False
        if loaded:
            mark_private_provider_credentials(client, bindings)
        return (
            provider in client.get_available_providers()
            and not compatible_provider_needs_key(client.get_provider(provider))
        )

    def _read_effective_config(self) -> "EffectiveConfig":
        from wairu.config.resolver import resolve_config

        return resolve_config(self.config_path, scope="runtime", track_provenance=True)

    async def _init_llmcore(self) -> None:
        """
        Initialize llmcore cognitive components.

        Sets up the GoalManager with proper storage and the AgentState.
        Uses the LLMCore instance from _load_config() for provider access.
        """
        try:
            from llmcore.autonomous.goals import GoalManager, GoalStore
            from llmcore.models import AgentState

            # Initialize goal manager with file-based storage
            # Use the same path as SessionManager for consistency
            goal_store_path = self._data_dir / "llmcore_goals.json"
            goal_store = GoalStore(str(goal_store_path))
            self._goal_manager = GoalManager(storage=goal_store)
            # Must call initialize() to load existing goals
            await self._goal_manager.initialize()

            # Create agent state with a default goal for interactive mode
            self._agent_state = AgentState(
                goal="Assist the user in interactive conversation",
            )

            logger.info("llmcore cognitive components initialized")

        except ImportError as e:
            logger.warning(f"llmcore cognitive modules not available: {e}")
            self._goal_manager = None
            self._agent_state = None
        except Exception as e:
            logger.warning(f"Failed to initialize llmcore: {e}")

    async def _session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        session_file = self._session_dir / f"{session_id}.json"
        return session_file.exists()

    async def _restore_session(self) -> None:
        """Restore an existing session.

        Reads the wairu session file, re-attaches to the recorded llmcore
        session id (the source of truth for transcripts, PR-2), and rebuilds
        the conversation transcript from ``LLMCore.get_session`` so the agent
        resumes with real prior context.  Old-format files (without
        ``llmcore_session_id``) restore counters only, exactly as before.
        """

        session_file = self._session_dir / f"{self.session_id}.json"

        def _read_json(path: Path) -> Any:
            with open(path) as f:
                return json.load(f)

        try:
            data = await asyncio.to_thread(_read_json, session_file)
        except Exception as e:
            logger.warning(f"Failed to restore session: {e}")
            return

        # A corrupt/truncated save can parse to a non-dict (e.g. [] or "x");
        # start fresh instead of crashing REPL startup.
        if not isinstance(data, dict):
            logger.warning(
                "Failed to restore session: %s does not contain a JSON object", session_file
            )
            return

        self._turn_count = data.get("turn_count", 0)
        sequence = data.get("turn_sequence")
        self._turn_sequence = sequence if type(sequence) is int else self._turn_count
        self._tokens_used = data.get("tokens_used", 0)
        if data.get("started_at"):
            self._started_at = data["started_at"]
        # Resume with the persisted provider/model unless overridden via CLI.
        if not self.recorded_pool_name:
            if not self.provider and data.get("provider"):
                self.provider = data["provider"]
                self.route_sources["provider"] = "saved session"
            if not self.model and data.get("model"):
                self.model = data["model"]
                self.route_sources["model"] = "saved session"

        # New-format files record the llmcore session id; attach to it.
        # Old-format files fall back to the wairu id (identical to before).
        recorded = data.get("llmcore_session_id")
        if recorded:
            self.llmcore_session_id = recorded

        await self._rebuild_transcript_from_llmcore()

        display_system_message(f"Resumed session: {self.session_id}")
        logger.info(f"Restored session: {self.session_id}")

    async def resume_llmcore_session(self, llmcore_session_id: str) -> None:
        """Re-attach the running REPL to another llmcore session (F2 /resume).

        Reuses the PR-2 restore path in place: swaps the active llmcore
        session id, rebuilds the visible transcript from llmcore's stored
        messages, re-attaches the tool dispatcher, and persists the new id
        so the next ``wairu run --session`` resumes it too.

        Args:
            llmcore_session_id: The llmcore session id to attach to.
        """
        from wairu.sessions.portable import read_portable_import
        from wairu.sessions.session_forks import validate_session_fork

        if llmcore_session_id != self.llmcore_session_id:
            if self._pending_attachments and getattr(self._ui, "manages_draft_images", False):
                raise ValueError("Clear staged images with /image clear before switching conversations")
            queue = self.recorded_followup_queue()
            if getattr(self._ui, "has_waiting_followups", False) is True or (
                queue is not None and await asyncio.to_thread(queue.entries)
            ):
                raise ValueError("Queued follow-ups belong to this conversation. Open another conversation with /sessions.")
        if llmcore_session_id != self.session_id:
            journal, workspace = default_journal(), str(Path.cwd().resolve())
            if await asyncio.to_thread(read_portable_import, journal, workspace, llmcore_session_id):
                raise ValueError("Open the import as its own conversation with /sessions or wairu run --resume")
            if await validate_session_fork(journal, workspace, llmcore_session_id, self._llmcore):
                raise ValueError("Open the fork as its own conversation with /sessions or wairu run --session")
        if self._swarm is not None:
            self._swarm.set_enabled(False)
        self.llmcore_session_id = llmcore_session_id
        await self._follow_archive_binding(validate=True)
        llmcore_session_id = self.llmcore_session_id
        await self._rebuild_transcript_from_llmcore()
        if self._tool_dispatcher is not None:
            self._tool_dispatcher.attach_session(llmcore_session_id)
        await self._save_session()

    async def _restore_turn_prompt(self, opening, turn, *, limit=None) -> None:
        await self._rebuild_transcript_from_llmcore(limit=limit, before_turn=turn)
        prompt = opening.get("display_prompt", opening.get("prompt", ""))
        background = "background_reply" in opening
        if background:
            from wairu.sessions.background_questions import background_answer_text

            prompt = background_answer_text(prompt)
        self._record_turn("user", prompt, kind="background_answer" if background else None)
        from wairu.repl.transcript import count_prompts

        self._turn_count = count_prompts(self._transcript)

    async def _rebuild_transcript_from_llmcore(self, *, limit: int | None = None, before_turn: str | None = None) -> None:
        """Reopen the display transcript without changing the model history."""
        from wairu.integrations.grimoire_runtime import bundled_runtime
        from wairu.repl.transcript import count_prompts, project_transcript, recorded_darwin_rows, recorded_turn_rows
        from wairu.sessions.darwin_dialogue import read_dialogue
        from wairu.sessions.session_history import recorded_display_turns, recorded_transcript_ranges

        if callable(rebound := getattr(self._ui, "conversation_rebound", None)):
            rebound()
        self._transcript = []
        chat_session = None
        has_imported_dialogue = False
        if self._llmcore is not None:
            try:
                native = await self._llmcore.get_session(self.llmcore_session_id)
                if self._record_coding_turns and (boundary := await self._settled_history_boundary()):
                    verify_settled_history(self._llmcore, native.messages, boundary)
                chat_session = native
            except Exception as exc:
                logger.debug("Native transcript unavailable (%s)", type(exc).__name__)

        workspace = str(Path.cwd().resolve())
        if chat_session is None:
            if limit is None or before_turn is not None:
                try:
                    turns = await asyncio.to_thread(
                        recorded_display_turns, default_journal(), workspace, self.session_id, self.llmcore_session_id,
                        before_turn=before_turn,
                    )
                except (OSError, ValueError, sqlite3.Error) as exc:
                    logger.debug("Recorded display transcript unavailable (%s)", type(exc).__name__)
                else:
                    imported = getattr(self, "_portable_import", None) or getattr(self, "_legacy_import", None)
                    history = imported["history"] if imported and self.llmcore_session_id == self.session_id else ()
                    has_imported_dialogue = bool(history and imported.get("dialogue"))
                    self._transcript = [*history, *(row for turn in turns for row in recorded_turn_rows(turn))]
        elif messages := (getattr(chat_session, "messages", None) or [])[:limit]:
            continuations = {bundled_runtime().render("wairu/turn/continuation_direct_answer").strip()}
            if self._grimoire_runtime is not None:
                continuations.add(self._grimoire_runtime.render("wairu/turn/continuation_direct_answer").strip())
            ranges, storage = [], None
            try:
                ranges = await asyncio.to_thread(
                    recorded_transcript_ranges, default_journal(), workspace, self.session_id, self.llmcore_session_id,
                )
                if ranges:
                    storage = storage_binding(self._llmcore)
            except (AttributeError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
                logger.debug("Recorded display ranges unavailable for %s: %s", self.session_id, exc)
            self._transcript = await asyncio.to_thread(
                project_transcript, messages, ranges, storage=storage, continuations=continuations,
            )

        if limit is None or before_turn is not None:
            try:
                prior_darwin = await asyncio.to_thread(
                    read_dialogue, default_journal(), workspace, self.session_id, limit=-1, before_turn=before_turn,
                    include_darwin_diagnostics=True, include_forks=True,
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.debug("Recorded Darwin display transcript unavailable (%s)", type(exc).__name__)
            else:
                if prior_darwin:
                    history = (row for row in reversed(prior_darwin)
                               if not has_imported_dialogue or not row.get("imported"))
                    self._transcript.extend(recorded_darwin_rows(history))
                    self._transcript.sort(key=lambda row: str(row.get("timestamp") or ""))
        if self._transcript:
            self._turn_count = count_prompts(self._transcript)
            logger.info(
                "Restored %d transcript message(s) for conversation %s",
                len(self._transcript),
                self.session_id,
            )

    async def _save_session(self) -> bool:
        """Save session state.

        The model history and recorded turns live in llmcore's store and the
        journal. This file holds the reattachment pointer and display metadata.
        """

        session_file = self._session_dir / f"{self.session_id}.json"

        data = {
            "session_id": self.session_id,
            "llmcore_session_id": self.llmcore_session_id,
            "turn_count": self._turn_count,
            "turn_sequence": self._turn_sequence,
            "tokens_used": self._tokens_used,
            "provider": self.provider,
            "model": self.model,
            "started_at": self._started_at,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

        def _write_json(path: Path) -> None:
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                        prefix=".session-", delete=False) as stream:
                    temporary = Path(stream.name)
                    json.dump(data, stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

        try:
            await asyncio.to_thread(_write_json, session_file)

            logger.info(f"Saved session: {self.session_id}")
            return True

        except Exception as e:
            logger.warning(f"Failed to save session: {e}")
            return False


__all__ = ["VALID_ENGINES", "REPLSession", "normalize_engine"]
