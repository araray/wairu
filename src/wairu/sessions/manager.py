# src/wairu/sessions/manager.py
"""
Wairu Session Manager

Manages session lifecycle for both interactive and autonomous modes:
- Session creation and restoration
- Goal management
- State persistence
- Autonomous session handling
- Autonomous infrastructure (GoalManager, ContextSynthesizer,
  ResourceMonitor, EscalationManager) integration
"""

import asyncio
import inspect
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from wairu.sessions import signals
from wairu.sessions.context_window import ContextWindowPolicy
from wairu.sessions.correlation import correlation_scope, record_attribution
from wairu.sessions.deferred_approvals import DeferredToolApprovals
from wairu.sessions.journal import contract_digest
from wairu.sessions.mutation_preview import MutationPreview
from wairu.sessions.resilience import RetryPolicy, retry_call
from wairu.sessions.signals import parse_control_signal
from wairu.sessions.tool_dispatch import (
    ApprovalContext,
    ToolDispatcher,
    convert_tools_to_llmcore,
    coding_loop_from_config,
    tool_role_mode_from_config,
)
from wairu.sessions.tool_outcomes import tool_effect_ok

logger = logging.getLogger(__name__)
_EXECUTION_ENGINES = {"lite", "darwin", "auto"}


def _llmcore_startup_message(error: Exception) -> str:
    from llmcore import exceptions

    failure_type = getattr(exceptions, "InitializationError", ())
    if isinstance(error, failure_type):
        if error.stage == "storage":
            fields = [name for name in error.fields if re.fullmatch(r"storage\.[a-z_]+(?:\.[a-z_]+)*", name)]
            if fields:
                return f"llmcore rejected storage configuration. Check {', '.join(fields)} in the active profile."
            return "llmcore could not open its storage. Check the configured session and vector stores."
        hint = {
            "configuration": "Check the active profile and its configuration sources.",
            "providers": "Check the configured provider and its credentials.",
            "search": "Check the configured search providers.",
            "media": "Check the media configuration.",
            "runtimes": "Check the runtime configuration.",
            "routing": "Check the model routing configuration.",
            "sessions": "Check the configured session store.",
            "embedding": "Check the embedding provider and model.",
            "memory": "Check the memory configuration.",
            "grimoire": "Check the configured Grimoire layers and required spells.",
        }.get(error.stage)
        if hint is not None:
            return f"llmcore could not initialize {error.stage}. {hint}"
    return "llmcore could not start. Check the active profile and installed dependencies."


class SessionManager:
    """
    Session Manager for Wairu.

    Handles session lifecycle including creation, restoration,
    persistence, and goal management.

    Args:
        config_path: Optional path to configuration file
        data_dir: Optional custom data directory
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ):
        self.config_path = config_path
        self._data_dir = data_dir or Path.home() / ".local" / "share" / "wairu"
        self._session_dir = self._data_dir / "sessions"
        self._goals_file = self._data_dir / "goals.json"

        # Ensure directories exist
        self._session_dir.mkdir(parents=True, exist_ok=True)

        # Goal manager (lazy initialized)
        self._goal_manager: Optional[Any] = None

    async def create_autonomous_session(
        self,
        goal: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_iterations: int = 10,
        max_cost_usd: float = 10.0,
        deadline: Optional[datetime] = None,
        execution_engine: str = "lite",
        session_id: Optional[str] = None,
        warm_up: bool = False,
        auto_decompose: bool = False,
        persona: Optional[str] = None,
        research: bool = False,
        isolate_goals: bool = False,
        before_work: Callable[["AutonomousSession"], Awaitable[None]] | None = None,
        validate_config: Callable[[Any], None] | None = None,
    ) -> "AutonomousSession":
        """
        Create a new autonomous session.

        Args:
            goal: The primary goal for the session
            provider: LLM provider to use
            model: Model to use
            max_iterations: Maximum cognitive cycle iterations
            max_cost_usd: Maximum cost in USD
            deadline: Optional deadline datetime
            execution_engine: Autonomous execution engine: "lite", "darwin", or "auto"
            session_id: Optional existing session ID to resume
            warm_up: Enable llmcore provider and embedding warm-up during startup
            isolate_goals: Persist this run's goals in its own workspace and session scope
            before_work: Admit work after runtime setup and before startup planning or hooks
            validate_config: Check llmcore's effective profile before opening runtime resources

        Returns:
            AutonomousSession instance
        """
        session_id = session_id or str(uuid.uuid4())[:8]
        goal_store_path = None
        if isolate_goals:
            key = contract_digest({"workspace": str(Path.cwd().resolve()), "session": session_id})
            goal_store_path = self._session_dir / "goals" / f"{key}.json"

        session = AutonomousSession(
            session_id=session_id,
            goal=goal,
            provider=provider,
            model=model,
            max_iterations=max_iterations,
            max_cost_usd=max_cost_usd,
            deadline=deadline,
            manager=self,
            execution_engine=execution_engine,
            warm_up=warm_up,
            auto_decompose=auto_decompose,
            persona=persona,
            research=research,
            goal_store_path=goal_store_path,
            validate_config=validate_config,
        )

        try:
            await session.initialize(before_work=before_work)
        except BaseException:
            try:
                await session.close()
            except Exception as exc:
                logger.debug("Failed to close an incomplete autonomous startup (%s)", type(exc).__name__)
            raise
        if session.startup_error is not None:
            return session

        # Save session metadata
        await self._save_session_metadata(
            session_id,
            {
                "type": "autonomous",
                "goal": goal,
                "provider": session.provider,
                "model": session.model,
                "execution_engine": session.execution_engine,
                "warm_up": bool(warm_up),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        return session

    async def get_active_goals(self) -> list[dict]:
        """
        Get all active goals.

        Returns:
            List of goal dictionaries
        """
        await self._ensure_goal_manager()

        try:
            if self._goal_manager:
                goals = await self._goal_manager.get_active_goals()
                return [
                    {
                        "id": str(g.id) if hasattr(g, "id") else str(uuid.uuid4()),
                        "description": g.description if hasattr(g, "description") else str(g),
                        "progress": g.progress if hasattr(g, "progress") else 0.0,
                        # Convert enum to string value
                        "status": g.status.value
                        if hasattr(g.status, "value")
                        else str(g.status)
                        if hasattr(g, "status")
                        else "active",
                    }
                    for g in goals
                ]
        except Exception as e:
            logger.warning(f"Failed to get goals from manager: {e}")

        # Fallback to file-based goals
        return await self._load_goals_from_file()

    async def set_primary_goal(self, goal_text: str) -> str:
        """
        Set a new primary goal.

        Args:
            goal_text: The goal description

        Returns:
            Goal ID
        """
        await self._ensure_goal_manager()

        goal_id = str(uuid.uuid4())[:8]
        goal_set = False

        try:
            if self._goal_manager:
                goal = await self._goal_manager.set_primary_goal(goal_text)
                if goal:
                    goal_id = goal.id[:8] if len(goal.id) > 8 else goal.id
                    goal_set = True
        except Exception as e:
            logger.warning(f"Failed to set goal via manager: {e}")

        # Only use file-based storage as fallback if GoalManager failed
        if not goal_set:
            await self._save_goal_to_file(goal_id, goal_text)

        return goal_id

    async def clear_all_goals(self) -> int:
        """
        Clear all active goals.

        Returns:
            Number of goals cleared
        """
        await self._ensure_goal_manager()

        count = 0

        try:
            if self._goal_manager:
                # Get all goals and delete them one by one
                all_goals = await self._goal_manager.get_all_goals()
                for goal in all_goals:
                    try:
                        await self._goal_manager.storage.delete_goal(goal.id)
                        count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete goal {goal.id}: {e}")
                # Reset the manager's internal state
                self._goal_manager = None
        except Exception as e:
            logger.warning(f"Failed to clear goals via manager: {e}")

        # Clear file-based goals (fallback storage)
        if self._goals_file.exists():
            goals = await self._load_goals_from_file()
            if not count:
                count = len(goals)
            self._goals_file.unlink()

        return count

    async def close(self) -> None:
        """Clean up resources."""
        self._goal_manager = None

    # Private helper methods

    async def _ensure_goal_manager(self) -> None:
        """Ensure goal manager is initialized."""
        if self._goal_manager is None:
            try:
                from llmcore.autonomous.goals import GoalManager, GoalStore

                # Use GoalStore with a file in our data directory
                goal_store_path = self._data_dir / "llmcore_goals.json"
                goal_store = GoalStore(str(goal_store_path))
                self._goal_manager = GoalManager(storage=goal_store)
                # Must call initialize() to load existing goals from storage
                await self._goal_manager.initialize()
            except ImportError:
                logger.debug("GoalManager not available")
            except Exception as e:
                logger.debug(f"Failed to initialize GoalManager: {e}")

    async def _save_session_metadata(
        self,
        session_id: str,
        metadata: dict,
    ) -> None:
        """Save session metadata to file."""
        session_file = self._session_dir / f"{session_id}.json"
        session_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    async def _load_goals_from_file(self) -> list[dict]:
        """Load goals from file."""
        if not self._goals_file.exists():
            return []

        try:
            data = json.loads(self._goals_file.read_text(encoding="utf-8"))
            return data.get("goals", [])
        except Exception as e:
            logger.warning(f"Failed to load goals: {e}")
            return []

    async def _save_goal_to_file(self, goal_id: str, goal_text: str) -> None:
        """Save a goal to file."""
        goals = await self._load_goals_from_file()

        goals.append(
            {
                "id": goal_id,
                "description": goal_text,
                "progress": 0.0,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        self._goals_file.write_text(
            json.dumps({"goals": goals}, indent=2),
            encoding="utf-8",
        )


class AutonomousSession:
    """
    Autonomous session for goal-driven execution.

    Manages a single autonomous run with a specific goal,
    tracking progress and handling iterations.  Uses LLMCore
    for actual LLM reasoning and optionally integrates:

    - **GoalManager** — LLM-powered goal decomposition and progress tracking.
    - **ContextSynthesizer** — multi-source context assembly (goals, recent,
      semantic, skills) with token-budget fitting.
    - **ResourceMonitor** — CPU / memory / cost / temperature constraint
      enforcement with automatic throttling.
    - **EscalationManager** — deduplication-aware escalation for human
      decisions.

    All autonomous infrastructure components are **optional**.  If any
    component fails to initialise the session falls back to the basic
    ``LLMCore.chat()`` loop that already works end-to-end.
    """

    def __init__(
        self,
        session_id: str,
        goal: str,
        provider: Optional[str],
        model: Optional[str],
        max_iterations: int,
        max_cost_usd: float,
        deadline: Optional[datetime],
        manager: "SessionManager",
        execution_engine: str = "lite",
        warm_up: bool = False,
        auto_decompose: bool = False,
        persona: Optional[str] = None,
        research: bool = False,
        goal_store_path: Path | None = None,
        validate_config: Callable[[Any], None] | None = None,
    ):
        self.session_id = session_id
        self.goal = goal
        self.provider = provider
        self.model = model
        self.max_iterations = max_iterations
        self.max_cost_usd = max_cost_usd
        self.deadline = deadline
        self._manager = manager
        self._validate_config = validate_config
        self._goal_store_path = goal_store_path
        self._requested_execution_engine = self._normalize_execution_engine(execution_engine)
        self._execution_engine = self._requested_execution_engine
        self.warm_up = bool(warm_up)
        self.auto_decompose = bool(auto_decompose)
        # F7: requested persona name (CLI --persona / [wairu.persona] default);
        # resolved to a PersonaProfile in initialize() (best-effort, off by
        # default).
        self._persona_name: Optional[str] = (persona or "").strip() or None
        self._persona_profile: Optional[Any] = None
        # F9: research preset flag (from `wairu research`). Combined with the
        # [wairu.research] enabled config in initialize() into _research_mode,
        # which gates structured research working memory + citation tools.
        # Default OFF so plain fly/REPL are unchanged.
        self._research_flag: bool = bool(research)
        self._research_mode: bool = False
        self._research_check_cost = 0.0
        self._research_check_tokens = 0

        # Runtime state
        self._iteration = 0
        self._total_cost = 0.0
        self._llmcore: Optional[Any] = None
        self._llmcore_startup_error: str | None = None
        self._darwin_manager: Optional[Any] = None
        self._darwin_unavailable_reason: Optional[str] = None
        self._darwin_pending_tool_approval: list[dict[str, Any]] = []
        self._darwin_registered_tool_count = 0
        # F9: raw structured tool results captured at the bridged-handler
        # boundary, keyed by tool name (FIFO), before llmcore stringifies and
        # truncates them into the iteration summaries.  Reattached to the
        # tool-execution records so source extraction works on the Darwin
        # engine (see _record_darwin_tool_result).
        self._darwin_tool_results: dict[str, list[Any]] = {}
        self._darwin_observability: Optional[Any] = None
        self._darwin_observability_sink: Optional[Any] = None
        self._darwin_observability_cursor = 0
        self._darwin_effects = None
        self._darwin_attempts = None
        self._darwin_model_checkpoint_available = False
        self._darwin_recovery_context = ""
        # W0: shared Grimoire control plane — the runtime owns the layered
        # instance; _grimoire aliases runtime.grimoire (the facade handed to
        # LLMCore.create and every grimoire consumer in this session).
        self._grimoire_runtime: Optional[Any] = None
        self._grimoire: Optional[Any] = None
        self._grimoire_prompt_registry: Optional[Any] = None
        self._grimoire_registered_rune_count = 0
        # W3: the session RuneCatalog (single tool-registration path) built
        # in _register_grimoire_plugin_tools; both engines read its policy.
        self._rune_catalog: Optional[Any] = None
        self._grimoire_procedural_selector: Optional[Any] = None
        self._grimoire_procedural_selection: Optional[Any] = None
        self._semantiscan_api: Optional[Any] = None
        self._memory_backend: Optional[Any] = None
        self._agent_state: Optional[Any] = None
        self._plan: list[str] = []
        self._runtime_config: Optional[dict[str, Any]] = None
        # F3: project context (WAIRU.md) block, computed once at
        # initialization and appended to every system prompt.
        self._project_context_block: str = ""

        # Autonomous infrastructure (all optional, initialised in initialize())
        self._goal_manager: Optional[Any] = None
        self._context_synthesizer: Optional[Any] = None
        self._resource_monitor: Optional[Any] = None
        self._escalation_manager: Optional[Any] = None
        self._recent_source: Optional[Any] = None
        self._current_subgoal: Optional[Any] = None
        self._plugin_registry: Optional[Any] = None
        self._tool_dispatcher: Optional[ToolDispatcher] = None
        # F1: MCP tool sources built from [wairu.mcp.servers.*]; connected
        # lazily on first dispatcher turn and closed in close().
        self._mcp_sources: list[Any] = []
        # F8: Grimoire rune tool sources built from [wairu.grimoire.skills];
        # loaded lazily on first dispatcher turn and closed in close().
        self._grimoire_sources: list[Any] = []

        # Explicit programmatic grants and the UI's separate one-use grants.
        self._approved_tools: set[str] = set()
        self._deferred_tool_approvals = DeferredToolApprovals()

        # F3: [wairu.hooks] runner (None = hooks disabled, the default).
        self._hook_runner: Optional[Any] = None
        self._session_start_hook_fired = False

        # F12: [wairu.budget] warn-once watcher (None = off, the default).
        self._budget_watcher: Optional[Any] = None

        # SF-1: [wairu.moderation] guard (None = disabled, the default).
        # Built once (see _init_tool_dispatcher); an enabled-but-broken config
        # raises loudly rather than silently dropping a requested safety net.
        self._moderation_guard: Optional[Any] = None
        self._moderation_built = False

        # F6: episodic-capture inputs (last response + tools used) and the
        # once-only guard for session-end capture.
        self._last_response: str = ""
        self._tools_used: set[str] = set()
        self._episode_captured = False

    @staticmethod
    def _normalize_execution_engine(engine: Optional[str]) -> str:
        """Normalize and validate the autonomous execution engine."""
        value = (engine or "lite").strip().lower()
        if not value:
            value = "lite"
        if value not in _EXECUTION_ENGINES:
            valid = ", ".join(sorted(_EXECUTION_ENGINES))
            raise ValueError(f"Unknown execution engine '{engine}'. Valid engines: {valid}")
        return value

    @property
    def execution_engine(self) -> str:
        """Effective execution engine for this session."""
        return self._execution_engine

    @property
    def startup_error(self) -> str | None:
        """Report an unavailable required runtime before an iteration can start."""
        if self._llmcore_startup_error is not None:
            return self._llmcore_startup_error
        if self._requested_execution_engine == "darwin":
            return self._darwin_unavailable_reason
        return None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def initialize(
        self, *, before_work: Callable[["AutonomousSession"], Awaitable[None]] | None = None,
    ) -> None:
        """Initialize the autonomous session with LLMCore and cognitive components.

        The runtime and caller admission precede goal planning and hooks.
        Optional infrastructure failures can fall back to the basic model loop.
        """
        try:
            # Prefer EnhancedAgentState (has working_memory for cross-iteration
            # accumulation of findings/sources); fall back to the base
            # AgentState when the cognitive models are unavailable.
            try:
                from llmcore.agents.cognitive.models import EnhancedAgentState

                self._agent_state = EnhancedAgentState(
                    goal=self.goal,
                    session_id=f"fly-{self.session_id}",
                )
            except ImportError:
                from llmcore.models import AgentState

                self._agent_state = AgentState(goal=self.goal)
            logger.info(f"Initialized autonomous session with goal: {self.goal[:50]}...")
        except ImportError as e:
            logger.warning(f"llmcore not fully available: {e}")

        # F9: resolve research mode (preset flag OR [wairu.research] enabled).
        # Must be settled before the plugin registry is built so the research
        # citation plugin is enabled only in research sessions.
        self._research_mode = self._resolve_research_mode()

        # 1. Build the shared Grimoire control plane BEFORE llmcore (W0):
        # the composed instance is passed into LLMCore.create so llmcore's
        # prompt registry and wairu's own spell renders read one view.
        # FAIL-LOUD by design: a broken user overlay aborts initialization
        # with an error naming the spell/layer — never a silent fallback.
        await self._init_grimoire()

        # 2. Initialize LLMCore for actual LLM calls (shares the grimoire).
        await self._init_llmcore()
        if self.startup_error is not None:
            return

        # 2b. Load the F3 project context (WAIRU.md) once; it is appended
        # to every system prompt built for this session.
        self._project_context_block = self._build_project_context_block()

        # 2b. Resolve the F7 persona (CLI --persona / [wairu.persona] default)
        # after grimoire so a persona's grimoire_spell overlay can render.
        # Off by default; a bad name warns and leaves no persona.
        self._resolve_persona()

        # 3. Initialize optional Semantiscan memory backend before Darwin
        # construction so PERCEIVE can retrieve external RAG context.
        await self._init_semantiscan_memory_backend()

        # 4. Initialize Darwin manager when requested. This must happen after
        # LLMCore is available because the manager shares LLMCore's providers,
        # storage, memory, tracing, prompts, and config.
        await self._init_darwin_manager()
        if self.startup_error is not None:
            return
        if before_work is not None:
            await before_work(self)

        # 5. Initialize GoalManager for goal decomposition + progress
        await self._init_goal_manager()

        # 6. Initialize ContextSynthesizer for multi-source context assembly
        await self._init_context_synthesizer()

        # 7. Initialize ResourceMonitor for constraint enforcement
        await self._init_resource_monitor()

        # 8. Initialize EscalationManager for human-decision routing
        await self._init_escalation_manager()

        # 9. Initialize PluginRegistry for tool discovery
        await self._init_plugin_registry()

        # 9b. Inject the LLMCore instance into any plugin that exposes
        # set_llmcore().  Without this, plugins like semantiscan that rely
        # on the shared LLMCore instance for retrieval/generation silently
        # fail their tools (e.g. get_context returns "LLMCore not configured").
        await self._inject_llmcore_into_plugins()

        # 9c. F9: give the research citation plugin a live accessor to the
        # accumulated deduped sources. No-op outside the research preset.
        self._inject_research_state_into_plugins()

        # 10. W3: register Wairu plugin tools ONCE as runtime Grimoire runes
        # through the RuneCatalog — the single tool path.  Runs BEFORE the
        # Darwin bridge so the [wairu.grimoire.tool_policy] overrides are
        # already stamped on the definitions both engines consume.
        await self._register_grimoire_plugin_tools()

        # 11. Bridge Wairu plugin tools into Darwin's ToolManager when both
        # systems are available (policy-stamped by step 10).
        await self._register_darwin_plugin_tools()

        # 12. Ask Grimoire for procedural spell/rune hints after runtime runes
        # have been registered. Recommendations are prompt context only; Wairu
        # plugin execution and approval remain the runtime boundary.
        await self._refresh_grimoire_procedural_selection()

        # 12b. Build the [wairu.hooks] runner and fire session_start once
        # (F3).  Hooks are disabled by default (empty section → no runner);
        # failures are logged, never fatal.
        await self._init_hooks()

        # 13. Build the shared ToolDispatcher for the lite (llmcore.chat) loop.
        # It owns the chat → tool-call → execute → feed-back loop and tracks
        # whether the system message has been sent (P5 fix).  Approval is
        # deferred in fly mode: the callback returns False for unapproved
        # tools so the fly UI can review each proposed invocation.
        self._init_tool_dispatcher()

    async def _init_hooks(self) -> None:
        """Build the ``[wairu.hooks]`` runner and fire ``session_start`` (F3)."""
        try:
            from wairu.sessions.hooks import build_hook_runner

            self._hook_runner = build_hook_runner(
                self._wairu_config_section("hooks"), provider_config=self._load_runtime_config(),
            )
            if self._hook_runner is not None:
                self._hook_runner.protect_provider_keys(getattr(getattr(self, "_llmcore", None), "config", None))
        except Exception as e:
            logger.warning("Hook config skipped: %s", e)
            self._hook_runner = None
        if self._hook_runner is not None and not self._session_start_hook_fired:
            self._session_start_hook_fired = True
            await asyncio.to_thread(self._hook_runner.run_session_start, self.session_id)

    def _init_tool_dispatcher(self) -> None:
        """Create the session-scoped ToolDispatcher for lite-engine iterations."""
        # F12: [wairu.budget] thresholds (missing/zero → disabled).  Built
        # once — re-entry (dispatcher rebuild) must not reset the
        # warn-once state.
        if self._budget_watcher is None:
            try:
                from wairu.sessions.usage import build_budget_watcher

                self._budget_watcher = build_budget_watcher(self._wairu_config_section("budget"))
            except Exception as e:
                logger.debug("Budget config skipped: %s", e)
                self._budget_watcher = None
        if self._llmcore is None:
            self._tool_dispatcher = None
            return
        tools: list[Any] = []
        if self._plugin_registry is not None:
            try:
                tools = self._plugin_registry.get_all_tools()
            except Exception as e:
                logger.debug("Tool collection for dispatcher failed: %s", e)
        # SF-1: build the [wairu.moderation] guard once (None = disabled, the
        # default no-op path).  Deliberately NOT wrapped in try/except: an
        # enabled-but-unbuildable gateway must fail loudly, never degrade to a
        # silently unmoderated session.
        if not self._moderation_built:
            from wairu.sessions.moderation import build_moderation_guard

            self._moderation_built = True
            self._moderation_guard = build_moderation_guard(
                self._wairu_config_section("moderation")
            )
        self._tool_dispatcher = ToolDispatcher(
            self._llmcore,
            f"fly-{self.session_id}",
            provider=self.provider,
            model=self.model,
            tools=tools,
            # F1 + F8: MCP-backed tools and Grimoire rune skills join the bus
            # as PR-1 sources.
            sources=(self._build_mcp_sources() + self._build_grimoire_sources()) or None,
            approval_callback=self._request_tool_approval,
            defer_pending_approvals=True,
            retry_policy=self._resilience_policy(),
            # C-1: bound what the lite loop replays per iteration.
            context_window=self._context_window_policy(),
            # F3: [wairu.hooks] pre/post-tool commands (None = disabled).
            hooks=self._hook_runner,
            # R-2: [wairu.protocol] tool_role guard ("auto" default).
            tool_role=tool_role_mode_from_config(self._wairu_config_section("protocol")),
            coding_loop=coding_loop_from_config(self._wairu_config_section("protocol")),
            # SF-1: [wairu.moderation] guard (None = disabled, the default).
            moderation=self._moderation_guard,
            # F7: active persona tool allowlist (None = all tools allowed).
            tool_allow=self._persona_tool_allow(),
            # W2: the autonomous tool-results continuation, rendered from the
            # pack with the signal tokens; resolved once per dispatcher and
            # threaded to BOTH feedback paths (native tool-role + legacy).
            continuation_instruction=self._require_grimoire_runtime().render(
                "wairu/fly/continuation_tool_results",
                goal_complete_token=signals.GOAL_COMPLETE,
                needs_escalation_token=signals.NEEDS_ESCALATION,
            ),
            # W3: the RuneCatalog stamps rune policy on the direct list and
            # syncs lazily-discovered (MCP) tools on first aggregation.
            rune_catalog=self._rune_catalog,
        )

    def get_usage_tally(self) -> Optional[Any]:
        """Accumulated LLM token/cost usage for this session (F12).

        Returns:
            The dispatcher's :class:`~wairu.sessions.usage.UsageTally`, or
            ``None`` when no dispatcher is wired (llmcore unavailable).
        """
        from wairu.sessions.usage import UsageTally

        tally = getattr(self._tool_dispatcher, "usage_tally", None)
        return tally if isinstance(tally, UsageTally) else None

    def get_research_state(self) -> dict[str, Any]:
        """Snapshot the F9 research working memory (goal + typed keys).

        Returns a plain dict of the accumulated research state — ``goal`` plus
        whichever of ``sources``/``findings``/``open_questions``/``sub_queries``/
        ``synthesis_draft``/``verifications`` are present. Empty ``{}`` outside
        the research preset or before the agent state exists. Used to auto-extract
        verification claims and to render the exported cited report. Never raises.
        """
        if not getattr(self, "_research_mode", False):
            return {}
        state = self._agent_state
        if state is None or not hasattr(state, "get_working_memory"):
            return {}
        out: dict[str, Any] = {"goal": self.goal}
        try:
            from wairu.sessions.research_state import RESEARCH_STATE_DEFAULTS

            for key in RESEARCH_STATE_DEFAULTS:
                value = state.get_working_memory(key, None)
                if value is not None:
                    out[key] = value
        except Exception as exc:
            logger.debug("Research-state snapshot failed: %s", exc)
        return out

    def set_research_evidence_observer(self, observe) -> None:
        """Subscribe to this run's built-in document research tools."""
        plugin = self._plugin_registry.get("research") if self._plugin_registry is not None else None
        setter = getattr(plugin, "set_evidence_observer", None)
        if callable(setter):
            setter(observe)

    def set_research_corpus_checkpoint(self, save, saved=None) -> None:
        """Bind this run's corpus lifecycle to its autonomous checkpoint."""
        plugin = self._plugin_registry.get("research") if self._plugin_registry is not None else None
        setter = getattr(plugin, "set_corpus_checkpoint", None)
        if callable(setter):
            citations = setter(save, saved)
            state = self._agent_state
            if citations and state is not None and hasattr(state, "get_working_memory"):
                from wairu.sessions.research_state import merge_sources

                sources, _ = merge_sources(state.get_working_memory("sources", []) or [], citations)
                state.set_working_memory("sources", sources)
        elif saved is not None:
            raise ValueError("The research plugin for this saved corpus is unavailable.")

    async def finish_research_corpus(self) -> None:
        """Release the corpus of a conclusively finished study."""
        plugin = self._plugin_registry.get("research") if self._plugin_registry is not None else None
        finish = getattr(plugin, "finish_corpus", None)
        if callable(finish):
            await finish()

    def research_corpus_retirement(self) -> dict | None:
        """Get the terminal cleanup target from the active study plugin."""
        plugin = self._plugin_registry.get("research") if self._plugin_registry is not None else None
        describe = getattr(plugin, "corpus_retirement", None)
        return describe() if callable(describe) else None

    def _log_budget_warnings(self) -> None:
        """Log each newly crossed ``[wairu.budget]`` threshold once (F12)."""
        if self._budget_watcher is None:
            return
        tally = self.get_usage_tally()
        if tally is None:
            return
        try:
            for message in self._budget_watcher.check(tally):
                logger.warning(message)
        except Exception as e:
            logger.debug("Budget check skipped: %s", e)

    def _build_mcp_sources(self) -> list[Any]:
        """Construct MCP tool sources from ``[wairu.mcp.servers.*]`` (F1).

        Sources connect lazily on their first dispatcher turn, so this never
        spawns a process; with zero MCP config it returns ``[]`` and the
        session behaves exactly as before.  Never raises — a broken MCP
        config degrades to no MCP tools with a warning.
        """
        try:
            from wairu.plugins.mcp_bridge import build_mcp_sources, load_mcp_config

            self._mcp_sources = list(build_mcp_sources(load_mcp_config(self._manager.config_path)))
        except Exception as e:
            logger.warning("MCP tool sources skipped: %s", e)
            self._mcp_sources = []
        return list(self._mcp_sources)

    def _build_grimoire_sources(self) -> list[Any]:
        """Construct Grimoire rune tool sources from ``[wairu.grimoire.skills]`` (F8).

        W3: the source reads the session's SHARED composed instance (user
        overlay included), filtered to contract-only runes.  With skills
        disabled (the default) it returns ``[]`` and the session behaves
        exactly as before.  Never raises — a broken grimoire config degrades
        to no rune tools with a warning.
        """
        try:
            from wairu.plugins.grimoire_runes import build_rune_sources

            self._grimoire_sources = list(
                build_rune_sources(
                    self._wairu_config_section("grimoire"), grimoire=self._grimoire
                )
            )
        except Exception as e:
            logger.warning("Grimoire rune tool sources skipped: %s", e)
            self._grimoire_sources = []
        return list(self._grimoire_sources)

    async def _init_llmcore(self) -> None:
        """Initialize LLMCore for LLM calls (sharing the grimoire instance)."""
        self._llmcore_startup_error = None
        try:
            from llmcore.api import LLMCore

            from wairu.credentials import llmcore_credential_options

            config_overrides = {}
            if self.provider:
                config_overrides["llmcore.default_provider"] = self.provider
            if self.model:
                config_overrides["llmcore.default_model"] = self.model
            if self.warm_up:
                config_overrides["llmcore.provider_warm_up_enabled"] = True
                config_overrides["llmcore.embedding_warm_up_enabled"] = True
            # C-1: wairu's [wairu.context].max_context_tokens cap is enforced
            # where wairu assembles prompt payloads itself — the dispatcher's
            # sliding window (ContextWindowPolicy) and the ContextSynthesizer
            # budget in _init_context_synthesizer().  It is deliberately NOT
            # written into llmcore config: llmcore has no runtime knob for it
            # ([autonomous.context] is never read by the Darwin engine), so
            # Darwin-internal context synthesis is not capped by this setting.

            config_path = str(self._manager.config_path) if self._manager.config_path else None
            create_kwargs: dict[str, Any] = {
                "config_file_path": config_path,
                "config_overrides": config_overrides if config_overrides else None,
                **llmcore_credential_options(LLMCore.create),
                **({"validate_config": self._validate_config} if self._validate_config is not None else {}),
            }
            # W0: hand llmcore the SHARED layered grimoire so its prompt
            # registry and wairu's renders (and runtime rune registrations)
            # read the same composed control plane.
            if self._grimoire is not None:
                create_kwargs["grimoire_instance"] = self._grimoire
            try:
                self._llmcore = await LLMCore.create(**create_kwargs)
            except TypeError as exc:
                if "grimoire_instance" not in create_kwargs or not self._factory_rejected_keyword(
                    exc, "grimoire_instance"
                ):
                    raise
                logger.debug(
                    "LLMCore.create rejected grimoire_instance; retrying without it: %s", exc
                )
                create_kwargs.pop("grimoire_instance")
                self._llmcore = await LLMCore.create(**create_kwargs)
            self._init_grimoire_prompt_registry()
            logger.info("LLMCore initialized for autonomous session")
        except ImportError:
            self._llmcore_startup_error = "llmcore could not be imported. Check the active Wairu installation."
        except Exception as e:
            self._llmcore_startup_error = _llmcore_startup_message(e)
        if self._llmcore_startup_error is not None:
            logger.warning("%s", self._llmcore_startup_error)

    async def _init_darwin_manager(self) -> None:
        """Initialize llmcore's Darwin enhanced agent manager when requested."""
        if self._requested_execution_engine == "lite":
            self._execution_engine = "lite"
            return

        if self._llmcore is None:
            reason = "LLMCore is unavailable"
            self._set_darwin_unavailable(reason)
            return

        factory = getattr(self._llmcore, "create_enhanced_agent_manager", None)
        if factory is None:
            reason = "LLMCore does not expose create_enhanced_agent_manager()"
            self._set_darwin_unavailable(reason)
            return

        try:
            factory_kwargs = {}
            if self._grimoire_prompt_registry is not None:
                factory_kwargs["prompt_registry"] = self._grimoire_prompt_registry
            if self._memory_backend is not None:
                factory_kwargs["memory_backend"] = self._memory_backend
            observability = self._ensure_darwin_observability()
            if observability is not None:
                factory_kwargs["observability"] = observability
            try:
                manager = factory(**factory_kwargs)
            except TypeError as exc:
                if not self._factory_rejected_keyword(exc, "observability"):
                    raise
                logger.debug(
                    "Darwin manager factory rejected observability; retrying without it: %s",
                    exc,
                )
                factory_kwargs.pop("observability", None)
                self._darwin_observability = None
                self._darwin_observability_sink = None
                self._darwin_observability_cursor = 0
                manager = factory(**factory_kwargs)
            if inspect.isawaitable(manager):
                manager = await manager
            from wairu.sessions.darwin_stream import keep_wairu_tool_catalog

            self._darwin_model_checkpoint_available = keep_wairu_tool_catalog(manager)
            self._darwin_manager = manager
            self._execution_engine = "darwin"
            self._darwin_unavailable_reason = None
            logger.info("Darwin execution engine initialized")
        except Exception as e:
            logger.debug("Darwin manager initialization failed (%s)", type(e).__name__)
            self._set_darwin_unavailable(
                "Darwin could not initialize with the active configuration. Check the engine and Grimoire settings."
            )

    def _ensure_darwin_observability(self) -> Optional[Any]:
        """Create a llmcore observability bridge for Darwin runs."""
        if self._darwin_observability is not None:
            return self._darwin_observability

        try:
            from llmcore.agents.observability import EventLogger, InMemorySink
            from llmcore.agents.observability_factory import ObservabilityComponents
        except Exception as exc:
            logger.debug("llmcore observability unavailable for Darwin bridge: %s", exc)
            return None

        sink = InMemorySink(max_events=200)
        event_logger = EventLogger(
            session_id=f"fly-{self.session_id}",
            sinks=[sink],
            default_tags=["wairu", "darwin"],
        )
        self._darwin_observability_sink = sink
        self._darwin_observability_cursor = 0
        self._darwin_observability = ObservabilityComponents(
            enabled=True,
            logger=event_logger,
            config={"source": "wairu.darwin"},
        )
        return self._darwin_observability

    @staticmethod
    def _factory_rejected_keyword(exc: TypeError, keyword: str) -> bool:
        """Return whether a factory TypeError means an unsupported keyword."""
        message = str(exc)
        return keyword in message and (
            "unexpected keyword" in message
            or "got an unexpected" in message
            or "invalid keyword" in message
        )

    def _set_darwin_unavailable(self, reason: str) -> None:
        """Record Darwin unavailability and apply auto-engine fallback."""
        self._darwin_manager = None
        self._darwin_unavailable_reason = reason
        if self._requested_execution_engine == "auto":
            self._execution_engine = "lite"
            logger.info("Darwin unavailable, falling back to lite engine: %s", reason)
        else:
            self._execution_engine = "darwin"
            logger.warning("Darwin execution engine unavailable: %s", reason)

    async def _init_goal_manager(self) -> None:
        """Initialize GoalManager for goal decomposition and tracking.

        Creates a GoalStore backed by a JSON file in the wairu data
        directory, then sets the primary goal (which may trigger LLM-
        powered decomposition if an LLM provider is available).
        """
        try:
            from llmcore.autonomous.goals import GoalManager, GoalStore

            goal_store_path = self._goal_store_path or self._manager._data_dir / "llmcore_goals.json"
            if self._goal_store_path is not None:
                goal_store_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            store = GoalStore(str(goal_store_path))
            settings = self._load_runtime_config().get("autonomous", {}).get("goals")
            options = {"storage": store, "prompt_registry": self._grimoire_prompt_registry}
            if settings:
                from llmcore.config.autonomous_config import GoalsAutonomousConfig

                self._goal_manager = GoalManager.from_config(GoalsAutonomousConfig.model_validate(settings), **options)
            else:
                self._goal_manager = GoalManager(**options)
            await self._goal_manager.initialize()
            if self._goal_store_path is not None:
                stored_goals = await self._goal_manager.get_all_goals()
                if any(goal.parent_id is None and goal.description == self.goal for goal in stored_goals):
                    return

            # Fly admits its planning calls against the study checkpoint and
            # budget. Goal initialization only records the primary goal.
            try:
                await self._goal_manager.set_primary_goal(self.goal, auto_decompose=False)
                logger.info("GoalManager: primary goal set")
            except TypeError:
                # Older GoalManager.set_primary_goal() may not accept
                # auto_decompose kwarg — fall back to basic set
                await self._goal_manager.set_primary_goal(self.goal)
                logger.info("GoalManager: primary goal set (no auto_decompose param)")
            except Exception as e:
                logger.warning(f"GoalManager: failed to set primary goal: {e}")

        except ImportError:
            logger.debug("GoalManager not available (llmcore.autonomous not installed)")
        except Exception as e:
            logger.info(f"GoalManager init skipped: {e}")

    async def plan_lite_research(self, attempts) -> tuple[list[str], dict, dict | None]:
        """Generate one tool-free research plan through the admitted model route."""
        from llmcore.models import Message, Role

        from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage, _MeteredDarwinProvider
        from wairu.sessions.research_context import prepare_research_planning_context
        from wairu.sessions.research_run import LITE_RESEARCH_PLAN, seal_lite_research_plan

        usage = DarwinUsage(tally=self.get_usage_tally(), admission=lambda: self._admit_darwin(usage.summary()),
                            max_model_attempts=1, fly_attempts=attempts)
        steps: list[str] = []
        try:
            usage.admit()
            goals = self._goal_manager
            provider = self._llmcore.get_provider(self.provider)
            model = self.model or provider.default_model
            instance = self._llmcore._provider_manager.configured_name(provider, preferred=self.provider)
            messages = [Message(role=Role(row["role"]), content=row["content"])
                        for row in goals.decomposition_messages(self.goal)]
            async with asyncio.timeout(usage.admit()):
                context, output_options = await prepare_research_planning_context(
                    self._llmcore, provider, instance or self.provider, model, messages, self._max_context_tokens(),
                )
            if not output_options:
                return steps, usage.summary(), context

            def checkpoint_plan(response):
                nonlocal steps
                try:
                    content = provider.extract_response_content(response)
                    steps = [goal.description for goal in goals.parse_decomposition(content)]
                except Exception as exc:
                    logger.warning("Research planning returned an invalid plan (%s)", type(exc).__name__)
                return {LITE_RESEARCH_PLAN: seal_lite_research_plan(self.session_id, steps, context=context)}

            transport = _MeteredDarwinProvider(
                provider, usage, instance, None, "goal_decomposition", checkpoint_result=checkpoint_plan,
            )
            async with asyncio.timeout(usage.admit()):
                await transport.chat_completion(model=model, context=messages, stream=False, **output_options)
        except DarwinStop as stop:
            if stop.reason not in ("cost_limit", "deadline"):
                raise
        except Exception as exc:
            logger.warning("Research planning could not produce a plan (%s)", type(exc).__name__)

        summary = usage.summary()
        self._total_cost += summary["budget_cost_usd"] or 0.0
        return steps, summary, None

    def use_research_plan(self, steps: list[str]) -> None:
        """Carry a saved plan into the Lite iteration prompt."""
        self._plan = steps.copy()

    async def _init_context_synthesizer(self) -> None:
        """Initialize ContextSynthesizer with goal, recent and semantic sources.

        Registers:
          - GoalContextSource    (priority 100) — if GoalManager is available
          - SemanticContextSource(priority 90)  — if semantiscan is available
          - RecentContextSource  (priority 80)  — always, for conversation history
        """
        try:
            from llmcore.context.sources.recent import RecentContextSource
            from llmcore.context.synthesis import ContextSynthesizer

            # C-1 layer 1: cap synthesized context by the configured absolute
            # budget so the per-iteration prompt augmentation stays bounded.
            max_context_tokens = self._max_context_tokens()
            synth_budget = max_context_tokens if max_context_tokens > 0 else 100_000
            self._context_synthesizer = ContextSynthesizer(max_tokens=synth_budget)

            # Always add a recent-context source
            self._recent_source = RecentContextSource(max_turns=20)
            self._context_synthesizer.add_source("recent", self._recent_source, priority=80)

            # Add goal source if GoalManager is available
            if self._goal_manager is not None:
                try:
                    from llmcore.context.sources.goals import GoalContextSource

                    goal_source = GoalContextSource(self._goal_manager)
                    self._context_synthesizer.add_source("goals", goal_source, priority=100)
                    logger.info("ContextSynthesizer: goal + recent sources registered")
                except Exception as e:
                    logger.debug(f"GoalContextSource not available: {e}")
            else:
                logger.info("ContextSynthesizer: recent source registered (no goal source)")

            # Add a semantic (RAG) source when the semantiscan API is available.
            # This is gated on the [wairu.semantiscan] memory integration being
            # enabled (which sets ``self._semantiscan_api`` in step 3 of
            # initialize()).  It lets the agent retrieve relevant indexed code
            # context every iteration.
            self._register_semantic_context_source()

            # Feed EnhancedAgentState.working_memory (accumulated findings /
            # sources / tool activity) back into each iteration's context.
            self._register_working_memory_source()

            # F6: recall relevant long-term memories for the goal each
            # iteration (no-op unless [wairu.memory] long_term is enabled).
            self._register_long_term_memory_source()

        except ImportError:
            logger.debug("ContextSynthesizer not available (llmcore.context not installed)")
        except Exception as e:
            logger.info(f"ContextSynthesizer init skipped: {e}")

    def _register_semantic_context_source(self) -> None:
        """Register a SemanticContextSource backed by semantiscan retrieval.

        No-op unless the semantiscan API was initialised (memory integration
        enabled).  Wraps ``SemantiscanAPI.retrieve`` in a ``(query, top_k)``
        adapter so the source's calling convention can't mismatch.
        """
        if self._context_synthesizer is None or self._semantiscan_api is None:
            return
        try:
            from llmcore.context.sources.semantic import SemanticContextSource
        except ImportError:
            logger.debug("SemanticContextSource not available in this llmcore")
            return

        section = self._wairu_config_section("semantiscan")
        collection = str(section.get("collection") or "default").strip() or "default"
        strategy = str(section.get("strategy") or "hybrid").strip() or "hybrid"
        defaults = self._semantiscan_default_kwargs(section)
        api = self._semantiscan_api

        async def _retrieval_fn(query: str, top_k: int = 10) -> list[dict[str, Any]]:
            kwargs = {**defaults, "collection": collection, "strategy": strategy, "top_k": top_k}
            try:
                results = await api.retrieve(query, **kwargs)
            except TypeError:
                # Older/stricter retrieve() signature — fall back to the basics.
                results = await api.retrieve(query, top_k=top_k)
            if results is None:
                return []
            return list(results)

        try:
            source = SemanticContextSource(retrieval_fn=_retrieval_fn)
            self._context_synthesizer.add_source("semantic", source, priority=90)
            logger.info(
                "ContextSynthesizer: semantic (semantiscan) source registered "
                "(collection=%s, strategy=%s)",
                collection,
                strategy,
            )
        except Exception as e:
            logger.debug(f"SemanticContextSource registration skipped: {e}")

    def _register_working_memory_source(self) -> None:
        """Register a WorkingMemoryContextSource backed by the agent state.

        No-op unless the agent state exposes ``working_memory`` (i.e. an
        ``EnhancedAgentState``).  The source reads the dict live each iteration
        so accumulated findings/sources are re-surfaced in the system prompt.
        """
        if self._context_synthesizer is None:
            return
        if not hasattr(self._agent_state, "working_memory"):
            return
        try:
            from wairu.sessions.working_memory_source import WorkingMemoryContextSource

            def _get_working_memory() -> dict[str, Any] | None:
                state = self._agent_state
                return getattr(state, "working_memory", None) if state is not None else None

            source = WorkingMemoryContextSource(_get_working_memory, priority=85)
            self._context_synthesizer.add_source("working_memory", source, priority=85)
            logger.info("ContextSynthesizer: working-memory source registered")
        except Exception as e:
            logger.debug(f"WorkingMemoryContextSource registration skipped: {e}")

    def _register_long_term_memory_source(self) -> None:
        """Register a LongTermMemoryContextSource for pre-iteration recall (F6).

        No-op unless ``[wairu.memory] long_term`` is enabled.  The source
        resolves the session-shared memory live through the plugin registry
        (built lazily by the memory plugin), so registration order relative
        to plugin init does not matter.  Best-effort — any failure degrades
        to no long-term recall.
        """
        if self._context_synthesizer is None:
            return
        try:
            from wairu.long_term_memory import (
                LongTermMemoryConfig,
                long_term_memory_from_registry,
            )
            from wairu.sessions.long_term_memory_source import LongTermMemoryContextSource

            config = LongTermMemoryConfig.from_section(self._wairu_config_section("memory"))
            if not config.enabled:
                return

            async def _get_memory() -> Any:
                return await long_term_memory_from_registry(self._plugin_registry)

            source = LongTermMemoryContextSource(_get_memory, lambda: self.goal, priority=80)
            self._context_synthesizer.add_source("long_term_memory", source, priority=80)
            logger.info("ContextSynthesizer: long-term memory source registered")
        except Exception as e:
            logger.debug(f"LongTermMemoryContextSource registration skipped: {e}")

    def _resolve_research_mode(self) -> bool:
        """Resolve whether structured research state is active for this session.

        On when the ``wairu research`` preset flag was passed OR when
        ``[wairu.research] enabled`` is set. Default OFF (best-effort; a config
        read failure degrades to the preset flag alone).
        """
        if getattr(self, "_research_flag", False):
            return True
        try:
            return bool(self._wairu_config_section("research").get("enabled", False))
        except Exception:
            return False

    def _accumulate_working_memory(self, result: dict) -> None:
        """Accumulate findings / tool activity into the agent's working memory.

        No-op unless the agent state supports ``set_working_memory`` (an
        ``EnhancedAgentState``).  Lists are capped to keep memory bounded.
        """
        state = self._agent_state
        if state is None or not hasattr(state, "set_working_memory"):
            return
        try:
            response = (result.get("response") or "").strip()
            if response:
                findings = list(state.get_working_memory("findings", []) or [])
                findings.append(f"[iter {self._iteration}] {response[:500]}")
                state.set_working_memory("findings", findings[-20:])

            tools = result.get("tools_executed") or []
            names = [t.get("tool_name") for t in tools if isinstance(t, dict) and t.get("tool_name")]
            if names:
                used = list(state.get_working_memory("tools_used", []) or [])
                used.extend(names)
                state.set_working_memory("tools_used", used[-50:])

            state.set_working_memory("iterations_completed", self._iteration)

            # F9: structured research state (typed keys + deduped sources).
            # Only under the research preset so plain fly/REPL are unchanged.
            if getattr(self, "_research_mode", False):
                self._accumulate_research_state(state, tools)
        except Exception as e:
            logger.debug(f"Working-memory accumulation failed: {e}")

    def _accumulate_research_state(self, state: Any, tools: list) -> None:
        """Populate the F9 research schema from this iteration's tool results.

        Ensures the typed research keys exist, then extracts sources from
        ``web_search`` / ``web_fetch`` results and dedups them (by normalized
        URL) into the ``sources`` list — a source seen twice is never re-added.
        """
        try:
            from wairu.sessions.research_state import (
                RESEARCH_STATE_DEFAULTS,
                merge_sources,
                merge_verifications,
                sources_from_tool_result,
                verifications_from_tool_result,
            )

            for key, default in RESEARCH_STATE_DEFAULTS.items():
                if state.get_working_memory(key, None) is None:
                    state.set_working_memory(
                        key, list(default) if isinstance(default, list) else default
                    )

            incoming: list[dict[str, Any]] = []
            for entry in tools:
                if not isinstance(entry, dict):
                    continue
                incoming.extend(
                    sources_from_tool_result(entry.get("tool_name"), entry.get("result"))
                )
                verified = verifications_from_tool_result(
                    entry.get("tool_name"), entry.get("result")
                )
                if verified is not None:
                    prior = state.get_working_memory("verifications", []) or []
                    state.set_working_memory("verifications", merge_verifications(prior, verified))

            if incoming:
                existing = list(state.get_working_memory("sources", []) or [])
                merged, added = merge_sources(existing, incoming)
                if added or merged != existing:
                    state.set_working_memory("sources", merged)
        except Exception as e:
            logger.debug(f"Research-state accumulation failed: {e}")

    async def _init_resource_monitor(self) -> None:
        """Initialize ResourceMonitor for constraint enforcement."""
        try:
            from llmcore.autonomous.resource import ResourceConstraints, ResourceMonitor

            constraints = ResourceConstraints(
                max_cpu_percent=80.0,
                max_memory_percent=85.0,
                max_hourly_cost_usd=self.max_cost_usd,
                max_daily_cost_usd=self.max_cost_usd * 3,
            )
            self._resource_monitor = ResourceMonitor(
                constraints=constraints,
                check_interval=timedelta(seconds=30),
            )
            await self._resource_monitor.start()
            logger.info("ResourceMonitor started")
        except ImportError:
            logger.debug("ResourceMonitor not available")
        except Exception as e:
            logger.info(f"ResourceMonitor init skipped: {e}")

    async def _init_escalation_manager(self) -> None:
        """Initialize EscalationManager for human-decision routing."""
        try:
            from llmcore.autonomous.escalation import (
                EscalationLevel,
                EscalationManager,
                EscalationReason,
            )

            self._escalation_manager = EscalationManager(
                dedup_window_seconds=60,
            )
            # Cache enums for _request_tool_approval so it doesn't need
            # runtime imports (avoids test module-stub issues).
            self._escalation_level_action = EscalationLevel.ACTION
            self._escalation_reason_approval = EscalationReason.APPROVAL_NEEDED
            logger.info("EscalationManager initialized")
        except ImportError:
            logger.debug("EscalationManager not available")
        except Exception as e:
            logger.info(f"EscalationManager init skipped: {e}")

    async def _init_plugin_registry(self) -> None:
        """Initialize PluginRegistry for tool discovery.

        Loads built-in, user, and installed plugins.  Plugin tools are
        made available to the agent via the system prompt (tool list is
        appended in ``_build_system_prompt``).
        """
        try:
            from wairu.plugins.registry import PluginRegistry

            # F6: the memory plugin must resolve its [wairu.memory]
            # long_term gate from THIS session's effective config (which
            # honors --config), not from its own user-config fallback.
            from wairu.plugins.registry import workspace_plugin_config

            plugin_config = workspace_plugin_config(self._wairu_config_section("plugins"))
            memory_section = self._wairu_config_section("memory")
            if memory_section:
                plugin_config["memory"] = dict(memory_section)
            # F12: honor [wairu.plugins.media] (enabled + max_bytes); the
            # media plugin defaults to enabled.
            media_section = self._wairu_config_section("plugins").get("media")
            if isinstance(media_section, dict) and media_section:
                plugin_config["media"] = dict(media_section)
            # F9: the web plugin resolves native_search routing from
            # [wairu.plugins.web] (native_search = auto|on|off, default auto).
            web_section = self._wairu_config_section("plugins").get("web")
            if isinstance(web_section, dict) and web_section:
                plugin_config["web"] = dict(web_section)
            # F9: enable the research citation plugin only under the research
            # preset ([wairu.research] or `wairu research`); it advertises no
            # tools otherwise, so plain fly is unchanged.
            if getattr(self, "_research_mode", False):
                research_section = self._wairu_config_section("plugins").get("research")
                research_cfg = dict(research_section) if isinstance(research_section, dict) else {}
                research_cfg["enabled"] = True
                # F9 part B: per-run ingestion gating lives under [wairu.research]
                # (ingest/keep_collection/max_ingest_bytes, all default OFF).
                research_top = self._wairu_config_section("research")
                for key in ("ingest", "keep_collection", "max_ingest_bytes"):
                    if key in research_top:
                        research_cfg[key] = research_top[key]
                # The user's default index — the run collection must stay distinct.
                default_index = self._wairu_config_section("semantiscan").get("collection")
                if default_index:
                    research_cfg.setdefault("default_collection", default_index)
                # Scope the ephemeral per-run collection to this session.
                research_cfg.setdefault("run_id", self.session_id)
                plugin_config["research"] = research_cfg

            registry = PluginRegistry(auto_enable_builtin=True, plugin_config=plugin_config)
            await registry.discover_and_load()

            # Notify plugins about the session
            await registry.notify_session_start(self.session_id)

            self._plugin_registry = registry

            tool_count = len(registry.get_all_tools())
            logger.info(
                "PluginRegistry: %d plugin(s), %d tool(s)",
                len(registry),
                tool_count,
            )
        except ImportError:
            logger.debug("PluginRegistry not available")
        except Exception as e:
            logger.info(f"PluginRegistry init skipped: {e}")
            self._plugin_registry = None

    async def _inject_llmcore_into_plugins(self) -> None:
        """Inject the shared LLMCore instance into plugins that accept it.

        Delegates to :func:`wairu.plugins.registry.inject_llmcore_into_plugins`
        (shared with REPL mode).  Non-fatal: a plugin without a ``set_llmcore``
        hook simply keeps operating standalone.
        """
        if self._plugin_registry is None or self._llmcore is None:
            return

        from wairu.plugins.registry import inject_llmcore_into_plugins

        await inject_llmcore_into_plugins(self._plugin_registry, self._llmcore, session_id=self.session_id)

    def _inject_research_state_into_plugins(self) -> None:
        """Give research-aware plugins a live accessor to the deduped sources (F9).

        No-op outside the research preset. The accessor reads
        ``EnhancedAgentState.working_memory["sources"]`` live, so the citation
        tools always see the current accumulation regardless of call order.
        """
        if not getattr(self, "_research_mode", False) or self._plugin_registry is None:
            return
        try:
            from wairu.plugins.registry import (
                inject_research_memory_into_plugins,
                inject_research_run_into_plugins,
                inject_research_state_into_plugins,
            )

            # F9 part B: scope the ephemeral per-run corpus collection.
            inject_research_run_into_plugins(self._plugin_registry, self.session_id)

            def _get_sources() -> list[dict[str, Any]]:
                state = self._agent_state
                if state is None or not hasattr(state, "get_working_memory"):
                    return []
                try:
                    return list(state.get_working_memory("sources", []) or [])
                except Exception:
                    return []

            inject_research_state_into_plugins(self._plugin_registry, _get_sources)
            # F9 Full: give research_verify the live draft/findings for claim
            # auto-extraction.
            inject_research_memory_into_plugins(self._plugin_registry, self.get_research_state)
            research_plugin = self._plugin_registry.get("research")
            set_judge = getattr(research_plugin, "set_claim_judge", None)
            if callable(set_judge):
                set_judge(self._judge_research_claims)
            capture = getattr(research_plugin, "capture_web_fetch", None)
            set_observer = getattr(self._plugin_registry.get("web"), "set_research_observer", None)
            if callable(capture) and callable(set_observer):
                set_observer(capture)
        except Exception as e:
            logger.debug(f"Research-state injection skipped: {e}")

    async def _judge_research_claims(self, prompt: str) -> str:
        """Make a stateless assessment on the run's selected route and account for its usage."""
        from wairu.sessions.research_claims import MAX_VERIFIER_OUTPUT

        chat = getattr(self._llmcore, "chat_with_usage", None)
        if not callable(chat) or self._total_cost + self._research_check_cost >= self.max_cost_usd:
            raise RuntimeError("Research verifier is unavailable within the run budget")
        if self.deadline is not None and datetime.now(timezone.utc) >= self.deadline:
            raise RuntimeError("Research verification exceeded the run deadline")
        system = self._require_grimoire_runtime().render_system("research/claim_verification")
        answer, usage = await chat(
            prompt, system_message=system, provider_name=self.provider, model_name=self.model,
            save_session=False, enable_rag=False, stream=False, tools=[], max_tokens=MAX_VERIFIER_OUTPUT,
        )
        if usage.is_available:
            input_tokens, output_tokens = usage.prompt_tokens or 0, usage.completion_tokens or 0
            self._research_check_tokens += input_tokens + output_tokens
            record_attribution(
                provider=usage.provider, model=usage.model,
                input_tokens=input_tokens, output_tokens=output_tokens, session_id=f"fly-{self.session_id}",
            )
            if usage.provider and usage.model:
                try:
                    estimate = self._llmcore.estimate_cost(
                        provider_name=usage.provider, model_name=usage.model,
                        prompt_tokens=input_tokens, completion_tokens=output_tokens,
                    )
                    if estimate.pricing_source != "unavailable":
                        self._research_check_cost += estimate.total_cost
                except Exception as exc:
                    logger.debug("Research verifier cost estimate unavailable: %s", type(exc).__name__)
        return answer

    def _load_runtime_config(self) -> dict[str, Any]:
        """Resolve this session's file configuration once."""
        from wairu.config.resolver import resolve_config

        if self._runtime_config is None:
            self._runtime_config = resolve_config(self._manager.config_path, scope="runtime").values
        return self._runtime_config

    def _wairu_config_section(self, name: str) -> dict[str, Any]:
        """Return a nested ``[wairu.<name>]`` config section."""
        wairu_config = self._load_runtime_config().get("wairu", {})
        if not isinstance(wairu_config, dict):
            return {}
        section = wairu_config.get(name, {})
        return section if isinstance(section, dict) else {}

    def _resolve_persona(self) -> None:
        """Resolve the F7 persona for this session (best-effort, off by default).

        Uses the requested ``--persona`` name, else the ``[wairu.persona]``
        default.  Any resolution failure warns and leaves ``_persona_profile``
        ``None`` — the session runs with no persona.
        """
        try:
            from wairu.personas import default_persona_name, resolve_persona

            config = self._load_runtime_config()
            name = self._persona_name or default_persona_name(config)
            if not name:
                return
            self._persona_profile = resolve_persona(name, config)
            self._persona_name = self._persona_profile.name
            logger.info("Persona active: %s", self._persona_profile.name)
        except Exception as e:
            logger.warning("Persona %r unavailable: %s", self._persona_name, e)
            self._persona_profile = None

    def _persona_prompt_section(self) -> str:
        """Render the active persona's prompt overlay (F7); ``""`` when none.

        Grimoire spells render through the live ``[wairu.grimoire]`` facade
        when available, degrading to ``system_prompt``/none with a warning.
        """
        if self._persona_profile is None:
            return ""
        try:
            from wairu.personas import render_persona_prompt_section

            return render_persona_prompt_section(
                self._persona_profile, grimoire=self._grimoire
            )
        except Exception as e:
            logger.debug("Persona overlay render skipped: %s", e)
            return ""

    def _persona_tool_allow(self) -> Optional[list[str]]:
        """The active persona's tool allowlist (F7), or ``None`` (all allowed)."""
        if self._persona_profile is None:
            return None
        return self._persona_profile.tool_allow

    def _persona_llmcore_id(self) -> Optional[str]:
        """The active persona's llmcore builtin id for the Darwin cycle (F7)."""
        if self._persona_profile is None:
            return None
        return self._persona_profile.llmcore_persona

    def _build_project_context_block(self) -> str:
        """Load the F3 project context block (WAIRU.md + git state) once.

        Reads ``[wairu.project]`` (missing → defaults) and walks up from
        the working directory for the context file.  Best-effort: any
        failure degrades to no project context.
        """
        try:
            from wairu.project_context import build_project_context_block

            return build_project_context_block(config=self._wairu_config_section("project"))
        except Exception as e:
            logger.debug("Project context skipped: %s", e)
            return ""

    def _resilience_policy(self) -> RetryPolicy:
        """Build the retry policy from ``[wairu.resilience]`` (R-1).

        Missing section or keys fall back to the
        :class:`~wairu.sessions.resilience.RetryPolicy` defaults.
        """
        return RetryPolicy.from_config(self._wairu_config_section("resilience"))

    def _context_window_policy(self) -> Optional[ContextWindowPolicy]:
        """Build the lite-loop context window policy from ``[wairu.context]`` (C-1).

        Returns ``None`` (legacy unbounded replay) when the section disables
        windowing; missing keys fall back to the policy defaults.
        """
        return ContextWindowPolicy.from_config(self._wairu_config_section("context"))

    def _max_context_tokens(self) -> int:
        """Absolute ``[wairu.context].max_context_tokens`` cap (0 = disabled)."""
        policy = self._context_window_policy()
        if policy is None:
            return 0
        return max(0, policy.max_context_tokens)

    async def _init_grimoire(self) -> None:
        """Build the shared Grimoire control-plane runtime (W0, fail-loud).

        Composes the layered instance (``llmcore-builtin`` < ``wairu-core``
        < optional user overlay from ``[wairu.grimoire] user_repo_path``)
        and validates that every wairu-required spell renders.  Deliberately
        NOT wrapped in try/except: grimoire is infrastructure — a broken
        overlay must abort startup with an error naming the spell and layer,
        never degrade to hardcoded prompts (there are none left).
        """
        from wairu.integrations.grimoire_runtime import build_grimoire_runtime

        section = self._wairu_config_section("grimoire")
        self._grimoire_runtime = await asyncio.to_thread(build_grimoire_runtime, section)
        self._grimoire = self._grimoire_runtime.grimoire
        logger.info(
            "Grimoire control plane initialized (layers: %s)",
            self._grimoire_runtime.grimoire.layers,
        )

    def _init_grimoire_prompt_registry(self) -> None:
        """Adopt llmcore's grimoire-backed prompt registry (thin wrapper).

        Since llmcore 0.52 the ``GrimoirePromptRegistryAdapter`` is built BY
        llmcore over the shared instance (``LLMCore.prompt_registry``); wairu
        just keeps a reference to hand to ``create_enhanced_agent_manager``.
        """
        self._grimoire_prompt_registry = getattr(self._llmcore, "prompt_registry", None)

    def _require_grimoire_runtime(self) -> Any:
        """The session's Grimoire runtime, lazily bundled-only if unset.

        ``initialize()`` builds the configured runtime (fail-loud, may
        include the user overlay); components exercised without a full
        ``initialize()`` (direct-call tests) fall back to the process-wide
        bundled-only runtime so prompts still come from the pack.
        """
        if self._grimoire_runtime is None:
            from wairu.integrations.grimoire_runtime import bundled_runtime

            # Prompt-rendering fallback only: self._grimoire (the tool/rune
            # side) stays None until a real initialize() builds the session
            # runtime.
            self._grimoire_runtime = bundled_runtime()
        return self._grimoire_runtime

    @property
    def grimoire_runtime(self) -> Optional[Any]:
        """The shared Grimoire control-plane runtime (W0), or ``None``."""
        return self._grimoire_runtime

    async def _init_semantiscan_memory_backend(self) -> None:
        """Initialize optional Semantiscan memory backend for Darwin PERCEIVE."""
        self._semantiscan_api = None
        self._memory_backend = None
        section = self._wairu_config_section("semantiscan")
        if not bool(section.get("enabled", False)):
            return

        if self._llmcore is None:
            logger.info("Semantiscan memory integration enabled but LLMCore is unavailable")
            return

        collection = str(section.get("collection") or "default").strip() or "default"
        strategy = str(section.get("strategy") or "hybrid").strip() or "hybrid"
        default_kwargs = self._semantiscan_default_kwargs(section)

        try:
            from llmcore.memory import SemantiscanMemoryBackend
            from semantiscan.api import SemantiscanAPI

            api_config = section.get("config")
            self._semantiscan_api = SemantiscanAPI.from_llmcore(
                self._llmcore,
                config=api_config if isinstance(api_config, dict) else None,
            )
            backend_kwargs = {
                "retrieve_fn": self._semantiscan_api.retrieve,
                "collection": collection,
                "strategy": strategy,
                "default_kwargs": default_kwargs,
            }
            consolidate_fn = getattr(self._semantiscan_api, "memory_consolidate", None)
            if callable(consolidate_fn):
                backend_kwargs["consolidate_fn"] = consolidate_fn
            try:
                self._memory_backend = SemantiscanMemoryBackend(**backend_kwargs)
            except TypeError as exc:
                if "consolidate_fn" not in backend_kwargs or not self._factory_rejected_keyword(
                    exc,
                    "consolidate_fn",
                ):
                    raise
                backend_kwargs.pop("consolidate_fn", None)
                self._memory_backend = SemantiscanMemoryBackend(**backend_kwargs)
            logger.info(
                "Semantiscan memory backend initialized: collection=%s strategy=%s",
                collection,
                strategy,
            )
        except ImportError:
            logger.info("Semantiscan memory integration enabled but semantiscan is not installed")
        except Exception as e:
            logger.warning("Semantiscan memory backend initialization failed: %s", e)

    def _semantiscan_default_kwargs(self, section: dict[str, Any]) -> dict[str, Any]:
        """Build semantiscan retrieve() defaults from Wairu config."""
        defaults: dict[str, Any] = {}
        for key in ("filters", "retrieval_config"):
            value = section.get(key)
            if isinstance(value, dict):
                defaults[key] = value

        for key in ("as_of", "actor_id", "workspace", "rerank_model"):
            value = str(section.get(key) or "").strip()
            if value:
                defaults[key] = value

        collections = section.get("collections")
        if isinstance(collections, list):
            defaults["collections"] = [str(item) for item in collections if str(item).strip()]

        if "top_k" in section:
            try:
                defaults["top_k"] = max(1, int(section["top_k"]))
            except (TypeError, ValueError):
                pass
        if "rerank" in section:
            defaults["rerank"] = bool(section["rerank"])
        return defaults

    async def _register_darwin_plugin_tools(self) -> None:
        """Register Wairu plugin tools with Darwin's llmcore ToolManager."""
        self._darwin_registered_tool_count = 0
        if self._darwin_manager is None or self._plugin_registry is None:
            return

        tool_manager = getattr(self._darwin_manager, "_tool_manager", None)
        if tool_manager is None:
            logger.debug("Darwin manager has no ToolManager; plugin tools not bridged")
            return

        try:
            wairu_tools = self._plugin_registry.get_all_tools()
            if not wairu_tools:
                return

            from llmcore.agents.tools import register_implementations

            llmcore_tools = convert_tools_to_llmcore(wairu_tools)
            implementations = {}
            registrations = []

            for wairu_tool, llmcore_tool in zip(wairu_tools, llmcore_tools, strict=False):
                impl_key = (
                    f"wairu.plugins.{self.session_id}."
                    f"{wairu_tool.name}.{id(wairu_tool.handler)}"
                )
                implementation = self._make_darwin_tool_handler(wairu_tool)
                metadata = self._darwin_tool_metadata(wairu_tool)
                implementations[impl_key] = implementation
                registrations.append((llmcore_tool, impl_key, implementation, metadata))

            register_implementations(implementations)

            registered = 0
            for llmcore_tool, impl_key, implementation, metadata in registrations:
                if self._upsert_darwin_tool(
                    tool_manager,
                    llmcore_tool,
                    impl_key,
                    implementation,
                    metadata,
                ):
                    registered += 1

            self._darwin_registered_tool_count = registered
            logger.info("Bridged %d Wairu plugin tool(s) into Darwin", registered)
        except Exception as e:
            logger.warning("Darwin plugin tool bridge skipped: %s", e)

    def _make_darwin_tool_handler(self, tool_def: Any) -> Any:
        """llmcore ToolManager implementation for a Wairu tool (fly surface).

        W4: a thin wrapper over the ONE
        :func:`~wairu.sessions.darwin_stream.build_darwin_tool_handler`
        pipeline (persona → pre_tool → moderation → approval → execute →
        record → post_tool).  The fly approval strategy queues the pending
        approval for the escalation UI and raises; a matching one-use grant
        or explicit programmatic pre-approval allows the call.
        approval now runs AFTER pre_tool/moderation — a vetoed or
        moderation-blocked call no longer queues a pending approval.
        """
        from wairu.sessions.darwin_stream import build_darwin_tool_handler, tool_argument_feedback_enabled

        return build_darwin_tool_handler(
            tool_def,
            persona_allow=self._persona_tool_allow,
            hooks=lambda: self._hook_runner,
            moderation=lambda: self._moderation_guard,
            approval=self._darwin_approval_strategy,
            tool_argument_feedback=tool_argument_feedback_enabled(self._wairu_config_section("darwin")),
            # F9: stash the raw structured result — the one place it is
            # still a dict (llmcore stringifies + truncates the return
            # value) — so tool-exec records keep the shape source
            # extraction needs.
            recorder=self._record_darwin_tool_result,
        )

    async def _darwin_approval_strategy(
        self, tool_def: Any, arguments: dict[str, Any],
    ) -> MutationPreview | None:
        """Offer the exact invocation or consume its one-use approval."""
        if tool_def.name in self._approved_tools:
            return None

        from wairu.sessions.coding_receipts import local_edit
        from wairu.sessions.mutation_preview import (
            bind_mutation_revision,
            compute_mutation_preview,
        )

        preview = None
        bound = None
        if local_edit(tool_def):
            preview = await asyncio.to_thread(
                compute_mutation_preview, tool_def.name, arguments, definition=tool_def,
            )
            if preview is None or preview.error or preview.proposed_revision is None:
                detail = preview.error if preview and preview.error else "target or revision unavailable"
                raise PermissionError(f"Could not prepare the file edit for review: {detail}")
            try:
                bound = bind_mutation_revision(arguments, preview)
            except ValueError as exc:
                raise PermissionError(str(exc)) from exc

        offer = self._deferred_tool_approvals.review(tool_def, arguments, preview, bound)
        if offer is not None:
            if offer not in self._darwin_pending_tool_approval:
                self._darwin_pending_tool_approval.append(offer)
            raise PermissionError(f"Tool '{tool_def.name}' requires Wairu approval before execution")

        return preview

    def _reset_darwin_tool_results(self) -> None:
        """Drop any buffered raw tool results before a fresh Darwin run/stream."""
        self._darwin_tool_results = {}

    def _record_darwin_tool_result(self, tool_name: str, result: Any) -> None:
        """Buffer a Darwin tool's raw structured result for later reattachment.

        Appended FIFO per tool name and consumed by
        :meth:`_take_darwin_tool_result` when building tool-execution records,
        so the records carry the dict shape (matching the lite engine) that F9
        source extraction needs.  Bounded so a long run can't grow it without
        limit.
        """
        name = str(tool_name or "").strip()
        if not name:
            return
        buffer = getattr(self, "_darwin_tool_results", None)
        if buffer is None:
            buffer = {}
            self._darwin_tool_results = buffer
        bucket = buffer.setdefault(name, [])
        bucket.append(result)
        if len(bucket) > 50:
            del bucket[:-50]

    def _take_darwin_tool_result(self, tool_name: str) -> Any:
        """Pop the oldest buffered raw result for *tool_name* (FIFO), else ``None``."""
        buffer = getattr(self, "_darwin_tool_results", None)
        if not buffer:
            return None
        bucket = buffer.get(str(tool_name or "").strip())
        if not bucket:
            return None
        return bucket.pop(0)

    @staticmethod
    def _darwin_tool_metadata(tool_def: Any) -> dict[str, Any]:
        """Build host metadata for llmcore tool inventories."""
        from wairu.sessions.darwin_stream import darwin_tool_metadata

        return darwin_tool_metadata(tool_def)

    @staticmethod
    def _upsert_darwin_tool(
        tool_manager: Any,
        tool: Any,
        implementation_key: str,
        implementation: Any,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Insert or replace a tool definition in llmcore's ToolManager."""
        from wairu.sessions.darwin_stream import upsert_darwin_tool

        return upsert_darwin_tool(
            tool_manager,
            tool,
            implementation_key,
            implementation,
            metadata,
        )

    def _build_rune_catalog(self) -> Optional[Any]:
        """Construct the session RuneCatalog over the shared instance (W3)."""
        if self._grimoire_runtime is None and self._grimoire is None:
            return None
        section = self._wairu_config_section("grimoire")
        try:
            from wairu.plugins.rune_catalog import RuneCatalog

            runtime = self._grimoire_runtime
            if runtime is None:
                # Direct-call/test path: wrap the bare facade so the catalog
                # can register runes (no reload hook available on a facade).
                from wairu.integrations.grimoire_runtime import GrimoireRuntime

                runtime = GrimoireRuntime(self._grimoire)
            return RuneCatalog(
                runtime,
                tool_policy=section.get("tool_policy"),
                rune_id_prefix=str(section.get("rune_id_prefix") or "wairu/plugins"),
                tool_tags=[str(item) for item in section.get("tool_tags", []) or []],
                overwrite=bool(section.get("overwrite_plugin_runes", True)),
                register_runes=section.get("register_plugin_tools", True) is not False,
            )
        except Exception as e:
            logger.warning("Rune catalog construction skipped: %s", e)
            return None

    async def _register_grimoire_plugin_tools(self) -> None:
        """Register plugin tools through the RuneCatalog (W3, single path).

        Builds the session :class:`~wairu.plugins.rune_catalog.RuneCatalog`
        over the shared instance and registers every enabled plugin's tools
        once — ``[wairu.grimoire.tool_policy]`` overrides are applied to the
        definitions BEFORE rune creation, so the rune (and both engines)
        carry the final policy.  MCP tools join lazily via ``catalog.sync``
        on the dispatcher's first aggregation.
        """
        self._grimoire_registered_rune_count = 0
        self._rune_catalog = self._build_rune_catalog()
        if self._rune_catalog is None or self._plugin_registry is None:
            return

        get_enabled = getattr(self._plugin_registry, "get_enabled", None)
        if callable(get_enabled):
            for plugin in list(get_enabled()):
                try:
                    tools = plugin.get_tools()
                    if not tools:
                        continue
                    self._rune_catalog.register_plugin(
                        str(getattr(plugin, "name", "wairu")),
                        tools,
                        version=str(getattr(plugin, "version", "1.0.0")),
                    )
                except Exception as e:
                    logger.warning(
                        "Rune registration failed for plugin %s: %s",
                        getattr(plugin, "name", "unknown"),
                        e,
                    )
        else:
            try:
                self._rune_catalog.register_plugin(
                    "wairu", self._plugin_registry.get_all_tools()
                )
            except Exception as e:
                logger.warning("Rune registration skipped: %s", e)

        count = self._rune_catalog.registered_rune_count
        self._grimoire_registered_rune_count = count
        if count:
            logger.info("Registered %d Wairu plugin rune(s) with Grimoire", count)

    async def _refresh_grimoire_procedural_selection(self) -> None:
        """Refresh optional Grimoire procedural recommendations for this goal."""
        self._grimoire_procedural_selector = None
        self._grimoire_procedural_selection = None
        if self._grimoire is None:
            return

        section = self._wairu_config_section("grimoire")
        if section.get("procedural_selection_enabled", True) is False:
            return

        try:
            from wairu.integrations.grimoire_procedural import (
                GrimoireProceduralSelectionConfig,
                GrimoireProceduralSelector,
            )

            config = GrimoireProceduralSelectionConfig.from_section(section)
            selector = GrimoireProceduralSelector(
                self._grimoire,
                plugin_registry=self._plugin_registry,
                config=config,
            )
            selection = await selector.select_for_goal(self.goal)
        except Exception as e:
            logger.warning("Grimoire procedural selection skipped: %s", e)
            return

        self._grimoire_procedural_selector = selector
        self._grimoire_procedural_selection = selection
        spell_count = len(getattr(selection, "spells", ()) or ())
        tool_count = len(getattr(selection, "tools", ()) or ())
        if spell_count or tool_count:
            logger.info(
                "Grimoire procedural selection found %d spell(s), %d tool(s)",
                spell_count,
                tool_count,
            )

    # ------------------------------------------------------------------
    # Iteration loop
    # ------------------------------------------------------------------

    async def run_iteration(self, prompt_augmentation: str = "", *, recovered_passages: list[dict] | None = None) -> dict:
        """
        Run one iteration of the cognitive cycle.

        When autonomous infrastructure is available:
        1. Check ResourceMonitor constraints (throttle/wait if needed).
        2. Synthesize context from GoalManager + recent history.
        3. Call LLMCore.chat() with synthesized system prompt.
        4. Record usage in ResourceMonitor.
        5. Update GoalManager progress.
        6. Feed turn into RecentContextSource.

        Falls back to basic LLMCore.chat() or stub if components
        are unavailable.

        Args:
            prompt_augmentation: Optional extra text from a solver strategy
                to prepend to the iteration prompt.

        Returns:
            Dictionary with iteration results.
        """
        self._iteration += 1

        # Resource check (non-blocking; warns but does not hard-block)
        resource_warning = await self._check_resources()

        # S-3: scope this iteration under ONE correlation id so events and
        # cost records emitted anywhere inside it (llmcore observability,
        # semantiscan bus, tool execution) can be attributed back to the
        # iteration.  No-op on environments without llmcore.shared_events.
        correlation_id = f"fly-{self.session_id}-i{self._iteration}"
        with self._deferred_tool_approvals.attempt(), correlation_scope(correlation_id):
            if self._execution_engine == "darwin":
                result = await self._run_darwin_iteration(
                    prompt_augmentation=prompt_augmentation,
                )
            elif self._llmcore is not None:
                from wairu.sessions.research_context import ResearchContextLimit

                try:
                    result = await self._run_llmcore_iteration(
                        prompt_augmentation=prompt_augmentation,
                        **({"recovered_passages": recovered_passages} if recovered_passages else {}),
                    )
                except ResearchContextLimit:
                    self._iteration -= 1
                    raise
            else:
                # No LLM configured at all — do not emit silent empty
                # iterations that look like progress.  Surface it loudly and
                # stop, rather than "completing" the goal with no work done.
                message = self.startup_error or "No language model is configured. Check the provider, model and credentials."
                logger.error("%s", message)
                result = {
                    "iteration": self._iteration,
                    "phase": "error",
                    "response": message,
                    "goal_complete": True,
                    "needs_escalation": True,
                    "escalation_message": message,
                    "cost": 0.0,
                    "engine": "lite",
                    "provider": self.provider,
                    "model": self.model,
                }

            result.setdefault("correlation_id", correlation_id)

            # Post-iteration bookkeeping
            await self._post_iteration(result)

        # Attach resource warning if any
        if resource_warning:
            result["resource_warning"] = resource_warning

        return result

    async def _check_resources(self) -> Optional[str]:
        """Check ResourceMonitor constraints before an iteration.

        Returns:
            Warning message string if resources are constrained, else None.
        """
        if self._resource_monitor is None:
            return None

        try:
            if not self._resource_monitor.can_proceed():
                logger.warning("Resource constraints active — attempting to wait")
                try:
                    available = await self._resource_monitor.wait_for_resources(timeout=60)
                except TimeoutError:
                    return "Resource constraints exceeded (CPU/memory/cost)"
                if not available:
                    return "Resource constraints exceeded (CPU/memory/cost)"
            if self._resource_monitor.should_throttle():
                throttle_seconds = self._resource_throttle_wait_seconds()
                if throttle_seconds > 0:
                    logger.info(
                        "Resource soft limit active — throttling for %.2fs",
                        throttle_seconds,
                    )
                    await asyncio.sleep(throttle_seconds)
                    return (
                        "Throttling due to resource pressure "
                        f"(waited {throttle_seconds:g}s)"
                    )
                return "Throttling due to resource pressure"
        except Exception as e:
            logger.debug(f"Resource check failed (non-fatal): {e}")

        return None

    def _resource_throttle_wait_seconds(self) -> float:
        """Return configured soft-throttle wait duration in seconds."""
        autonomous = self._wairu_config_section("autonomous")
        value = autonomous.get("resource_throttle_wait_seconds", 0.0)
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return 0.0
        return min(max(seconds, 0.0), 300.0)

    async def _post_iteration(self, result: dict) -> None:
        """Post-iteration bookkeeping: update goals, recent context, resources."""
        if self._research_check_cost or self._research_check_tokens:
            result["cost"] = result.get("cost", 0.0) + self._research_check_cost
            self._total_cost += self._research_check_cost
            for field in ("tokens", "tokens_used"):
                result[field] = result.get(field, 0) + self._research_check_tokens
            self._research_check_cost = 0.0
            self._research_check_tokens = 0
        response_text = result.get("response") or ""

        # F6: track episodic-capture inputs (outcome snippet + tools used).
        if response_text:
            self._last_response = response_text
        for executed in result.get("tools_executed") or []:
            if isinstance(executed, dict) and executed.get("tool_name"):
                self._tools_used.add(str(executed["tool_name"]))

        # Accumulate findings/tool activity into EnhancedAgentState.working_memory
        self._accumulate_working_memory(result)

        # Feed into recent context source
        if self._recent_source is not None and response_text:
            try:
                self._recent_source.add_turn(
                    "user",
                    f"[Iteration {self._iteration}] Goal: {self.goal}",
                )
                self._recent_source.add_turn("assistant", response_text)
            except Exception as e:
                logger.debug(f"RecentContextSource update failed: {e}")

        # Record usage in ResourceMonitor (tokens + cost)
        cost = result.get("cost", 0.0)
        if self._resource_monitor is not None:
            try:
                self._resource_monitor.record_usage(
                    tokens=result.get("tokens", 0),
                    cost_usd=cost,
                )
            except Exception as e:
                logger.debug(f"ResourceMonitor record_usage failed: {e}")

        # Update GoalManager progress
        if self._goal_manager is not None:
            try:
                phase = result.get("phase", "")
                goal_complete = result.get("goal_complete", False)

                if phase == "error":
                    # Report failure so GoalManager tracks attempts/backoff
                    active = await self._goal_manager.get_active_goals()
                    for g in active:
                        await self._goal_manager.report_failure(
                            g.id,
                            reason=result.get("escalation_message", "iteration error"),
                        )
                        break
                elif goal_complete:
                    # Mark first active goal as completed (progress → 1.0)
                    active = await self._goal_manager.get_active_goals()
                    for g in active:
                        await self._goal_manager.report_success(
                            g.id,
                            progress_delta=1.0,
                            notes=response_text[:200] if response_text else "completed",
                        )
                        break
                elif response_text:
                    # Incremental progress for successful non-completing iterations
                    active = await self._goal_manager.get_active_goals()
                    for g in active:
                        await self._goal_manager.report_success(
                            g.id,
                            progress_delta=0.1,
                            notes=f"Iteration {self._iteration}",
                        )
                        break
            except Exception as e:
                logger.debug(f"GoalManager update failed: {e}")

    async def _run_darwin_iteration(self, prompt_augmentation: str = "") -> dict:
        """Run one bounded Darwin iteration through llmcore's enhanced manager."""
        if self._darwin_manager is None:
            return self._darwin_unavailable_result()

        from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage, darwin_tool_catalog_scope, record_darwin_usage

        usage = DarwinUsage(admission=lambda: self._admit_darwin(usage.summary()), effects=self._darwin_effects,
                            fly_attempts=self._darwin_attempts)
        try:
            self._darwin_pending_tool_approval = []
            self._reset_darwin_tool_results()
            run_kwargs: dict[str, Any] = {
                "goal": self._darwin_goal(),
                "context": prompt_augmentation or None,
                "max_iterations": 1,
                "provider_name": self.provider,
                "model_name": self.model,
                "session_id": f"fly-{self.session_id}",
                "skip_goal_classification": True,
            }
            # F7: apply the persona on the bounded path too (the streaming
            # escape hatch); only when the profile maps to an llmcore builtin.
            persona_id = self._persona_llmcore_id()
            if persona_id:
                run_kwargs["persona"] = persona_id
            from wairu.sessions.darwin_state import bind_darwin_state

            self._agent_state = bind_darwin_state(
                self._agent_state, goal=self.goal, session_id=run_kwargs["session_id"],
            )
            run_kwargs["agent_state"] = self._agent_state
            previous_iteration = self._agent_state.iteration_count

            try:
                with usage.track(self._agent_state), darwin_tool_catalog_scope(
                    self._darwin_manager, self._persona_tool_allow()
                ):
                    usage.admit()
                    result = await self._darwin_manager.run(**run_kwargs)
                result_agent_state = self._result_value(result, "agent_state", None)
                if result_agent_state is not None:
                    self._agent_state = result_agent_state
            finally:
                await record_darwin_usage(
                    self._llmcore, run_kwargs["session_id"], getattr(self._agent_state, "iterations", None),
                    observed=usage, after_iteration=previous_iteration,
                )

            response_text = self._result_value(result, "final_answer", "")
            error = self._result_value(result, "error", None)
            success = bool(self._result_value(result, "success", False))
            state_answer = self._result_value(result_agent_state, "final_answer", None)
            if (
                success and not error and self._result_value(result_agent_state, "is_finished", False) is True
                and isinstance(state_answer, str) and state_answer.strip()
            ):
                # The bounded cycle can return an iteration-limit notice after
                # it has already committed the final answer to its state.
                response_text = state_answer
            tokens = int(self._result_value(result, "total_tokens", 0) or 0)
            darwin_iterations = int(self._result_value(result, "iteration_count", 0) or 0)
            iteration_summaries = self._darwin_iteration_summaries(result)
            tools_executed = self._darwin_tools_executed([
                summary for summary in iteration_summaries
                if type(number := summary.get("iteration_number")) is not int or number > previous_iteration
            ])
            darwin_state = self._darwin_agent_state_snapshot(result)
            observability_events = self._darwin_observability_events()

            failed_with_error = bool(error and not success)
            pending_approval = list(self._darwin_pending_tool_approval)
            needs_escalation = failed_with_error or bool(pending_approval)
            escalation_message = str(error or "") if failed_with_error else ""
            if pending_approval and not escalation_message:
                first = pending_approval[0]
                escalation_message = (
                    f"Tool '{first['tool_name']}' (risk={first['risk_level']}) "
                    f"requests approval.\nArguments: {first['arguments']}"
                )

            result_dict = {
                "iteration": self._iteration,
                "phase": "error" if failed_with_error else "darwin",
                "response": str(response_text or ""),
                "goal_complete": success and not pending_approval,
                "needs_escalation": needs_escalation,
                "escalation_message": escalation_message,
                "cost": 0.0,
                "tokens": tokens,
                "tokens_used": tokens,
                "pricing_available": False,
                "tools_executed": tools_executed,
                "engine": "darwin",
                "provider": self.provider,
                "model": self.model,
                "darwin_iterations": darwin_iterations,
            }
            if iteration_summaries:
                result_dict["darwin_iteration_summaries"] = iteration_summaries
            if darwin_state:
                result_dict["darwin_state"] = darwin_state
            if pending_approval:
                result_dict["pending_tool_approval"] = pending_approval
            if observability_events:
                result_dict["darwin_observability_events"] = observability_events
            self._apply_darwin_usage(result_dict, usage.summary())
            return result_dict
        except DarwinStop as stop:
            result_dict = self._darwin_stop_result(stop.reason, stop.detail)
            self._apply_darwin_usage(result_dict, usage.summary())
            return result_dict
        except Exception as e:
            logger.exception("Darwin iteration failed")
            failure = {
                "iteration": self._iteration,
                "phase": "error",
                "response": "",
                "goal_complete": False,
                "needs_escalation": True,
                "escalation_message": f"Darwin iteration failed: {e}",
                "cost": 0.0,
                "tokens": 0,
                "tokens_used": 0,
                "pricing_available": False,
                "tools_executed": [],
                "engine": "darwin",
                "provider": self.provider,
                "model": self.model,
                "darwin_iterations": 0,
            }
            self._apply_darwin_usage(failure, usage.summary())
            return failure

    def _admit_darwin(self, unaccounted: dict) -> float | None:
        from wairu.sessions.darwin_stream import DarwinStop

        remaining = None
        if self.deadline is not None:
            remaining = (self.deadline - datetime.now(self.deadline.tzinfo)).total_seconds()
            if remaining <= 0:
                raise DarwinStop("deadline")
        cost = self._total_cost + self._research_check_cost + (unaccounted["budget_cost_usd"] or 0.0)
        if cost >= self.max_cost_usd:
            raise DarwinStop("cost_limit")
        return remaining

    def _darwin_goal(self) -> str:
        # Darwin's PLAN and THINK read the goal. The cycle's context field is
        # used by finalization, so recovery evidence must arrive earlier.
        return "\n\n".join(filter(None, (self.goal, self._darwin_recovery_context)))

    def _darwin_stop_result(self, reason: str, detail: str, *, streaming: bool = False) -> dict:
        state = self._agent_state
        summary = None
        if state is not None:
            state.termination_reason = reason
            state.pending_tool_call = None
            state.pending_validation = None
            state.awaiting_human_approval = False
            state.pending_approval_prompt = None
            if (iteration := state.current_iteration) is not None:
                # A limit can land between ACT and reflection. Preserve the
                # tool receipt and history before emitting the checkpoint.
                iteration.update_token_totals_from_phases()
                state.complete_iteration(success=False)
                summary = iteration.to_history_summary()

        result = self._darwin_streaming_result({
            "status": "stopped", "is_final": True, "stop_reason": reason,
            "darwin_iteration": state.iteration_count if state is not None else 0,
        })
        result.pop("pending_tool_approval", None)
        result["needs_escalation"] = False
        result["escalation_message"] = ""
        result["streaming"] = streaming
        result["response"] = detail
        if summary is not None:
            result["tools_executed"] = self._darwin_tools_executed([summary])
        return result

    def _apply_darwin_usage(self, result: dict, usage: dict) -> None:
        if not usage["model_attempts"]:
            return
        result["usage"] = usage
        result["tokens"] = result["tokens_used"] = usage["total_tokens"]
        cost = usage["budget_cost_usd"]
        result["pricing_available"] = cost is not None
        result["cost"] = cost or 0.0
        self._total_cost += result["cost"]

    def _darwin_unavailable_result(self) -> dict:
        """Build a standard iteration result for unavailable Darwin execution."""
        message = self.startup_error or self._darwin_unavailable_reason or "Darwin execution engine unavailable"
        return {
            "iteration": self._iteration,
            "phase": "error",
            "response": "",
            "goal_complete": False,
            "needs_escalation": True,
            "escalation_message": message,
            "cost": 0.0,
            "tokens": 0,
            "tokens_used": 0,
            "pricing_available": False,
            "tools_executed": [],
            "engine": "darwin",
            "provider": self.provider,
            "model": self.model,
            "darwin_iterations": 0,
        }

    # ------------------------------------------------------------------
    # F4: streaming Darwin path
    # ------------------------------------------------------------------

    def darwin_streaming_enabled(self) -> bool:
        """``[wairu.darwin] streaming`` gate (default ``True``).

        The darwin engine itself is opt-in (``--engine darwin`` /
        ``[wairu.autonomous] execution_engine``), so streaming defaults ON
        for it.  ``streaming = false`` restores the bounded
        ``run(max_iterations=1)`` loop unchanged.
        """
        section = self._wairu_config_section("darwin")
        return bool(section.get("streaming", True))

    @property
    def darwin_streaming_available(self) -> bool:
        """Whether llmcore exposes the cognitive-cycle streaming surface."""
        if self._darwin_manager is None:
            return False
        from wairu.sessions.darwin_stream import streaming_available

        return streaming_available(self._darwin_manager)

    async def run_darwin_streaming(
        self,
        prompt_augmentation: str = "",
        max_iterations: Optional[int] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream Darwin cognitive iterations as Wairu iteration-result dicts (F4).

        Yields one dict per Darwin iteration, shaped like
        :meth:`_run_darwin_iteration` results plus live-update fields
        (``phase``/``action``/``observation``/``progress``/``is_final``/
        ``streaming``).  The last yielded dict has ``is_final=True`` — goal
        complete, escalation required (pending tool approval or llmcore
        HITL stop), error, or the iteration budget exhausted.

        Bookkeeping parity with :meth:`run_iteration`: each update
        increments the Wairu iteration counter, runs under its own S-3
        correlation id, and goes through :meth:`_post_iteration`
        (ResourceMonitor tokens, goal progress, working memory, recent
        context).  Resource constraints are checked **at update
        boundaries** — llmcore exposes no mid-iteration hook, so a limit
        crossed inside an iteration is enforced when that iteration's
        update arrives.

        When the streaming surface is unavailable (older llmcore, Darwin
        manager missing) this degrades to ONE bounded
        :meth:`run_iteration` call so callers need no fallback of their own.

        Args:
            prompt_augmentation: Optional context for this stream segment
                (e.g. the approved-tool retry note).
            max_iterations: Darwin iteration budget for this segment
                (default: the session's ``max_iterations``).
        """
        if self._darwin_manager is None or not self.darwin_streaming_available:
            result = await self.run_iteration(prompt_augmentation=prompt_augmentation)
            result.setdefault("streaming", False)
            result["is_final"] = True
            yield result
            return

        budget = self.max_iterations if max_iterations is None else int(max_iterations)
        if budget <= 0:
            return

        from wairu.sessions.darwin_state import bind_darwin_state
        from wairu.sessions.darwin_stream import (
            DarwinStop, DarwinUsage, record_darwin_usage, stream_cognitive_updates,
        )

        self._agent_state = bind_darwin_state(
            self._agent_state, goal=self.goal, session_id=f"fly-{self.session_id}",
        )
        previous_iteration = self._agent_state.iteration_count
        accounted = 0
        usage = DarwinUsage(
            admission=lambda: self._admit_darwin(usage.summary(accounted)), effects=self._darwin_effects,
            fly_attempts=self._darwin_attempts,
        )

        self._darwin_pending_tool_approval = []
        self._reset_darwin_tool_results()
        # [wairu.darwin] skip_validation (default True): Wairu governs plugin
        # tools at its bridged handler, so llmcore's internal VALIDATE phase is
        # redundant; set False to re-enable it as an extra safety layer.
        sv = self._wairu_config_section("darwin").get("skip_validation")
        if sv is None:
            skip_validation = True
        elif isinstance(sv, bool):
            skip_validation = sv
        else:
            skip_validation = str(sv).strip().lower() in ("1", "true", "yes", "on")
        stream = stream_cognitive_updates(
            self._darwin_manager,
            agent_state=self._agent_state,
            session_id=f"fly-{self.session_id}",
            goal=self._darwin_goal(),
            max_iterations=budget,
            provider=self.provider,
            model=self.model,
            context=prompt_augmentation,
            # F7: apply the persona to the Darwin cognitive cycle when the
            # profile maps to an llmcore builtin (None = default persona).
            persona=self._persona_llmcore_id(),
            skip_validation=skip_validation,
            usage=usage,
            tool_allow=self._persona_tool_allow(),
        )
        self._deferred_tool_approvals.begin_attempt()
        try:
            while True:
                # Resource check at the update boundary (may throttle/sleep).
                resource_warning = await self._check_resources()

                # S-3: the upcoming Darwin iteration's LLM/tool work happens
                # inside this anext() await — scope it under ONE correlation
                # id so cost/events attribute back to the iteration.
                correlation_id = f"fly-{self.session_id}-i{self._iteration + 1}"
                try:
                    with correlation_scope(correlation_id):
                        usage.admit()
                        update = await stream.__anext__()
                except StopAsyncIteration:
                    return
                except DarwinStop as stop:
                    self._iteration += 1
                    result = self._darwin_stop_result(stop.reason, stop.detail, streaming=True)
                except Exception as e:
                    logger.exception("Darwin streaming iteration failed")
                    self._iteration += 1
                    result = self._darwin_unavailable_result()
                    result["escalation_message"] = f"Darwin streaming failed: {e}"
                    result["streaming"] = True
                    result["is_final"] = True
                else:
                    self._iteration += 1
                    result = self._darwin_streaming_result(update)
                self._apply_darwin_usage(result, usage.summary(accounted))
                accounted = len(usage.records)
                result["correlation_id"] = correlation_id
                if resource_warning:
                    result["resource_warning"] = resource_warning
                with correlation_scope(correlation_id):
                    await self._post_iteration(result)
                yield result
                if result.get("is_final"):
                    return
        finally:
            self._deferred_tool_approvals.end_attempt()
            try:
                await stream.aclose()
            finally:
                await record_darwin_usage(
                    self._llmcore, f"fly-{self.session_id}", getattr(self._agent_state, "iterations", None),
                    observed=usage, after_iteration=previous_iteration,
                )
                self._total_cost += usage.summary(accounted)["budget_cost_usd"] or 0.0

    def _darwin_streaming_result(self, update: dict[str, Any]) -> dict[str, Any]:
        """Map one normalized streaming update onto the iteration-result shape.

        Consumes any pending tool approvals queued by the bridged handlers
        during this iteration — a non-empty queue turns the update into an
        escalation (``is_final=True``) so the caller can prompt and start a
        fresh stream segment after :meth:`approve_tool`.
        """
        status = str(update.get("status") or "")
        is_final = bool(update.get("is_final"))
        error = update.get("error")
        stop_reason = update.get("stop_reason")
        message = str(update.get("message") or "")
        action = update.get("action")
        observation = update.get("observation")
        tool_failed = update.get("tool_failed") is True

        pending_approval = list(self._darwin_pending_tool_approval)
        self._darwin_pending_tool_approval = []

        failed_with_error = bool(error) and status in ("error", "circuit_breaker_tripped")
        needs_escalation = bool(pending_approval) or (failed_with_error and is_final)
        escalation_message = ""
        if failed_with_error and is_final:
            escalation_message = str(error)
        if stop_reason == "human_approval_required":
            needs_escalation = True
            prompt = getattr(self._agent_state, "pending_approval_prompt", None)
            escalation_message = str(prompt or message or "Darwin requests human approval")
        if pending_approval and not escalation_message:
            first = pending_approval[0]
            escalation_message = (
                f"Tool '{first['tool_name']}' (risk={first['risk_level']}) "
                f"requests approval.\nArguments: {first['arguments']}"
            )

        tokens = int(update.get("tokens_used") or 0)
        tools_executed: list[dict[str, Any]] = []
        if action:
            record: dict[str, Any] = {
                "tool_name": str(action),
                "arguments": {},
                "success": not (error or tool_failed),
            }
            structured = self._take_darwin_tool_result(str(action))
            if structured is not None:
                record["result"] = structured
                record["success"] = tool_effect_ok(str(action), record)
            if observation:
                if not record["success"]:
                    record["error"] = str(observation)
                elif structured is None:
                    record["result"] = str(observation)
            tools_executed.append(record)

        result: dict[str, Any] = {
            "iteration": self._iteration,
            "phase": "error" if failed_with_error else str(update.get("phase") or "darwin"),
            "response": message,
            "goal_complete": status == "complete" and not pending_approval,
            "needs_escalation": needs_escalation,
            "escalation_message": escalation_message,
            "cost": 0.0,
            "tokens": tokens,
            "tokens_used": tokens,
            "pricing_available": False,
            "tools_executed": tools_executed,
            "engine": "darwin",
            "provider": self.provider,
            "model": self.model,
            "darwin_iterations": int(update.get("darwin_iteration") or 0),
            "streaming": True,
            "is_final": is_final or needs_escalation,
            "progress": float(update.get("progress") or 0.0),
            "action": action,
            "action_args": update.get("action_args"),
            "observation": observation,
            "tool_failed": tool_failed,
            "plan_step": update.get("plan_step"),
            "status": status,
        }
        if stop_reason:
            result["stop_reason"] = stop_reason
        if error:
            result["error"] = str(error)
        if pending_approval:
            result["pending_tool_approval"] = pending_approval
        if result["is_final"]:
            darwin_state = self._darwin_agent_state_snapshot(
                {"agent_state": self._agent_state}
            )
            if darwin_state:
                result["darwin_state"] = darwin_state
        observability_events = self._darwin_observability_events()
        if observability_events:
            result["darwin_observability_events"] = observability_events
        return result

    @staticmethod
    def _result_value(result: Any, key: str, default: Any = None) -> Any:
        """Read an AgentResult attribute or equivalent dict key."""
        if isinstance(result, dict):
            return result.get(key, default)
        return getattr(result, key, default)

    def _darwin_iteration_summaries(self, result: Any) -> list[dict[str, Any]]:
        """Read bounded Darwin iteration summaries from an AgentResult."""
        summaries = self._result_value(result, "iteration_summaries", None)
        if summaries is None:
            to_dict = getattr(result, "to_dict", None)
            if callable(to_dict):
                try:
                    data = to_dict()
                except Exception as exc:
                    logger.debug("Darwin result to_dict() failed: %s", exc)
                else:
                    if isinstance(data, dict):
                        summaries = data.get("iteration_summaries")

        if not isinstance(summaries, list):
            return []
        return [summary for summary in summaries if isinstance(summary, dict)]

    def _darwin_observability_events(self) -> list[dict[str, Any]]:
        """Return new bounded llmcore diagnostics emitted during the last run."""
        sink = self._darwin_observability_sink
        if sink is None:
            return []

        try:
            events = sink.get_events()
        except Exception as exc:
            logger.debug("Darwin observability events unavailable: %s", exc)
            return []

        new_events = events[self._darwin_observability_cursor :]
        self._darwin_observability_cursor = len(events)

        summaries: list[dict[str, Any]] = []
        for event in new_events:
            summary = self._darwin_observability_event_summary(event)
            if summary is not None:
                summaries.append(summary)
        return summaries

    def _darwin_observability_event_summary(
        self,
        event: Any,
    ) -> Optional[dict[str, Any]]:
        """Convert an llmcore event to Wairu's bounded checkpoint shape."""
        try:
            data = event.to_dict() if callable(getattr(event, "to_dict", None)) else {}
        except Exception as exc:
            logger.debug("Darwin observability event serialization failed: %s", exc)
            return None

        if not isinstance(data, dict):
            return None
        if data.get("event_type") != "context_failure" and data.get("category") != "rag":
            return None

        summary: dict[str, Any] = {}
        for key in (
            "event_id",
            "timestamp",
            "session_id",
            "execution_id",
            "category",
            "event_type",
            "severity",
            "iteration",
            "phase",
            "error_type",
            "recoverable",
            "query",
            "query_type",
            "source",
            "source_id",
            "num_results",
            "results_truncated",
            "top_score",
            "avg_score",
            "threshold_score",
        ):
            if data.get(key) is not None:
                summary[key] = data[key]

        error_message = data.get("error_message")
        if error_message:
            summary["error_message"] = str(error_message)[:1000]

        tags = data.get("tags")
        if isinstance(tags, list):
            summary["tags"] = [str(tag)[:80] for tag in tags[:20]]

        documents_used = data.get("documents_used")
        if isinstance(documents_used, list):
            summary["documents_used"] = [
                str(document)[:200] for document in documents_used[:20]
            ]

        payload = data.get("data")
        if isinstance(payload, dict):
            summary["data"] = self._bounded_observability_payload(payload)

        return summary

    @classmethod
    def _bounded_observability_payload(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """Bound nested llmcore diagnostic data before checkpointing."""
        return {
            str(key)[:80]: cls._bounded_observability_value(value)
            for key, value in list(payload.items())[:20]
        }

    @classmethod
    def _bounded_observability_value(cls, value: Any) -> Any:
        """Convert diagnostic payload values to bounded JSON-safe values."""
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return value[:1000]
        if isinstance(value, dict):
            return {
                str(key)[:80]: cls._bounded_observability_value(item)
                for key, item in list(value.items())[:20]
            }
        if isinstance(value, list):
            return [cls._bounded_observability_value(item) for item in value[:20]]
        return str(value)[:1000]

    def _darwin_tools_executed(
        self,
        iteration_summaries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert Darwin iteration summaries to Wairu tool-execution records."""
        tools_executed: list[dict[str, Any]] = []
        for summary in iteration_summaries:
            action = summary.get("action")
            tool_result = summary.get("tool_result")
            if not isinstance(action, dict) or not isinstance(tool_result, dict):
                continue

            tool_name = str(action.get("name") or "").strip()
            if not tool_name:
                continue

            arguments = action.get("arguments")
            is_error = bool(tool_result.get("is_error", False))
            record: dict[str, Any] = {
                "tool_name": tool_name,
                "arguments": arguments if isinstance(arguments, dict) else {},
                "success": bool(tool_result.get("execution_success", not is_error))
                and not is_error,
            }

            content = str(tool_result.get("content") or "")
            # Consume payloads from this iteration even when ACT rejected the
            # result, so the next call cannot inherit a previous tool's output.
            structured = self._take_darwin_tool_result(tool_name)
            if structured is not None:
                record["result"] = structured
                record["success"] = tool_effect_ok(tool_name, record)
            if is_error:
                record["error"] = content
            elif structured is None:
                record["result"] = content

            if "truncated" in tool_result:
                record["truncated"] = bool(tool_result["truncated"])
            if "execution_time_ms" in tool_result:
                record["execution_time_ms"] = self._safe_float(
                    tool_result.get("execution_time_ms"),
                )
            if "iteration_number" in summary:
                record["iteration"] = self._safe_int(summary.get("iteration_number"))

            tools_executed.append(record)
        return tools_executed

    def _darwin_agent_state_snapshot(self, result: Any) -> Optional[dict[str, Any]]:
        """Extract bounded, JSON-safe state from a Darwin AgentResult."""
        agent_state = self._result_value(result, "agent_state", None)
        if agent_state is None:
            return None

        plan = self._bounded_string_list(getattr(agent_state, "plan", []), limit=20)
        statuses = self._bounded_string_list(
            getattr(agent_state, "plan_steps_status", []),
            limit=20,
            max_chars=80,
        )
        current_index = self._safe_int(getattr(agent_state, "current_plan_step_index", 0))
        current_step = plan[current_index] if 0 <= current_index < len(plan) else ""

        snapshot: dict[str, Any] = {
            "session_id": str(getattr(agent_state, "session_id", "") or ""),
            "iteration_count": self._safe_int(getattr(agent_state, "iteration_count", 0)),
            "progress_estimate": self._safe_float(
                getattr(agent_state, "progress_estimate", 0.0)
            ),
            "is_finished": bool(getattr(agent_state, "is_finished", False)),
            "current_plan_step_index": current_index,
            "current_plan_step": current_step,
            "plan": plan,
            "plan_steps_status": statuses,
            "total_tokens_used": self._safe_int(getattr(agent_state, "total_tokens_used", 0)),
            "total_tool_calls": self._safe_int(getattr(agent_state, "total_tool_calls", 0)),
            "awaiting_human_approval": bool(
                getattr(agent_state, "awaiting_human_approval", False)
            ),
        }

        final_answer = getattr(agent_state, "final_answer", None)
        if final_answer:
            snapshot["final_answer"] = str(final_answer)[:2000]

        pending_prompt = getattr(agent_state, "pending_approval_prompt", None)
        if pending_prompt:
            snapshot["pending_approval_prompt"] = str(pending_prompt)[:1000]

        pending_tool_call = getattr(agent_state, "pending_tool_call", None)
        if pending_tool_call is not None:
            pending_name = self._result_value(pending_tool_call, "name", "")
            if pending_name:
                snapshot["pending_tool_name"] = str(pending_name)

        to_resume_snapshot = getattr(agent_state, "to_resume_snapshot", None)
        if callable(to_resume_snapshot):
            try:
                snapshot["resume_snapshot"] = to_resume_snapshot(
                    max_iterations=5,
                    max_string_chars=4000,
                    max_observation_chars=2000,
                )
            except Exception as exc:
                logger.debug("Darwin resume snapshot skipped: %s", exc)

        return snapshot

    @staticmethod
    def _bounded_string_list(
        values: Any,
        *,
        limit: int,
        max_chars: int = 500,
    ) -> list[str]:
        """Convert an iterable into a bounded list of bounded strings."""
        if not values:
            return []
        try:
            return [str(value)[:max_chars] for value in list(values)[:limit]]
        except TypeError:
            return []

    @staticmethod
    def _safe_int(value: Any) -> int:
        """Best-effort integer conversion for agent-state snapshots."""
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _safe_float(value: Any) -> float:
        """Best-effort float conversion for agent-state snapshots."""
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0

    async def _run_llmcore_iteration(
        self, prompt_augmentation: str = "", *, recovered_passages: list[dict] | None = None,
    ) -> dict:
        """Run a real cognitive iteration using LLMCore.chat().

        If ContextSynthesizer is available, uses it to build a rich
        system prompt.  Otherwise falls back to the static prompt.

        When plugin tools are available, they are passed to LLMCore as
        native tool definitions.  If the LLM responds with tool calls,
        the dispatch loop executes them (with HITL approval for
        ``requires_approval=True`` tools) and feeds results back.

        Args:
            prompt_augmentation: Optional solver-provided text to prepend
                to the iteration prompt.
        """
        turn_options = {}
        from wairu.sessions.research_context import ResearchContextLimit

        if self._research_flag:
            from wairu.sessions.research_context import fit_research_iteration_prompt
            from wairu.sessions.research_receipt import render_recovered_passages

            passages = recovered_passages or []
            system_prompts: dict[bool, str] = {}

            async def render(count: int, include_background: bool):
                if include_background not in system_prompts:
                    system_prompts[include_background] = await self._build_system_prompt(
                        include_synthesized=include_background,
                    )
                brief = render_recovered_passages(passages[-count:]) if count else ""
                augmentation = "\n\n".join(filter(None, (brief, prompt_augmentation)))
                return system_prompts[include_background], self._render_iteration_prompt(
                    augmentation, include_plan=include_background,
                )

            fitted = await fit_research_iteration_prompt(
                self._llmcore, self.provider, self.model,
                input_limit=self._max_context_tokens(), passages=len(passages), render=render,
            )
            system_prompt, iteration_prompt = fitted.system, fitted.query
            turn_options["research_response_reserve"] = fitted.response_reserve
            context = {"recovered_passages": fitted.passages, "available_passages": len(passages),
                       "background_included": fitted.includes_background}
        else:
            system_prompt = await self._build_system_prompt()
            iteration_prompt = self._render_iteration_prompt(prompt_augmentation)
            context = None

        # ── Run the chat + tool-dispatch loop via the shared dispatcher ──
        # The dispatcher owns the chat → tool_calls → execute → feed-back loop
        # (shared with REPL mode) and only sends the system message on the
        # first chat() of the session (P5 fix).
        if self._tool_dispatcher is None:
            self._init_tool_dispatcher()

        try:
            # Keep the dispatcher's tool set current with the registry.
            if self._plugin_registry is not None:
                try:
                    self._tool_dispatcher.set_tools(self._plugin_registry.get_all_tools())
                except Exception as e:
                    logger.debug("Tool refresh failed (non-fatal): %s", e)

            turn = await self._tool_dispatcher.run_turn(iteration_prompt, system_prompt, **turn_options)
            response_text = turn.response_text
            tools_executed = turn.tools_executed
            pending_approvals = turn.pending_approvals

            # ── Cost tracking ────────────────────────────────────────
            cost = 0.0
            total_tokens = 0
            pricing_available = True
            try:
                # Use the dispatcher's effective session id: in windowed mode
                # (C-1) it carries a unique suffix and differs from
                # f"fly-{self.session_id}".
                info = self._llmcore.get_last_interaction_context_info(
                    self._tool_dispatcher.session_id
                )
                if info and hasattr(info, "prompt_tokens") and hasattr(info, "completion_tokens"):
                    total_tokens = (info.prompt_tokens or 0) + (info.completion_tokens or 0)
                    estimate = self._llmcore.estimate_cost(
                        provider_name=info.provider or self.provider or "ollama",
                        model_name=info.model or self.model or "",
                        prompt_tokens=info.prompt_tokens or 0,
                        completion_tokens=info.completion_tokens or 0,
                    )
                    if estimate.pricing_source == "unavailable":
                        # Local model with no pricing — cost is meaningless
                        cost = 0.0
                        pricing_available = False
                    else:
                        cost = estimate.total_cost
            except Exception:
                pass

            self._total_cost += cost

            # F12: [wairu.budget] — log each crossed threshold once.
            self._log_budget_warnings()

            # Check for completion/escalation signals in visible response
            # text. The parser strips reasoning-model <think> blocks before
            # matching legacy GOAL_COMPLETE / NEEDS_ESCALATION markers.
            control_signal = parse_control_signal(response_text)
            goal_complete = control_signal.goal_complete
            needs_escalation = control_signal.needs_escalation
            escalation_msg = control_signal.escalation_message

            # If any tool was denied pending approval, escalate so the
            # UI layer can prompt for the precise invocation.
            if pending_approvals:
                goal_complete = False
                needs_escalation = True
                first = pending_approvals[0]
                escalation_msg = (
                    f"Tool '{first['tool_name']}' (risk={first['risk_level']}) "
                    f"requests approval.\nArguments: {first['arguments']}"
                )

            result_dict: dict[str, Any] = {
                "iteration": self._iteration,
                "phase": "act" if tools_executed else "think",
                "response": response_text,
                "goal_complete": goal_complete,
                "needs_escalation": needs_escalation,
                "escalation_message": escalation_msg,
                "cost": cost,
                "tokens": total_tokens,
                "tokens_used": total_tokens,
                "pricing_available": pricing_available,
                "tools_executed": tools_executed,
                "provider": self.provider,
                "model": self.model,
            }
            if pending_approvals:
                result_dict["pending_tool_approval"] = pending_approvals
            if context is not None:
                result_dict["research_iteration_context"] = context
            return result_dict

        except ResearchContextLimit:
            raise
        except Exception as e:
            logger.error(f"LLMCore iteration failed: {e}")
            return {
                "iteration": self._iteration,
                "phase": "error",
                "response": "",
                "goal_complete": False,
                "needs_escalation": True,
                "escalation_message": f"LLM call failed: {e}",
                "cost": 0.0,
                "tokens": 0,
                "tokens_used": 0,
                "provider": self.provider,
                "model": self.model,
            }

    async def _request_tool_approval(
        self,
        tool_def: Any,
        arguments: dict[str, Any],
        context: ApprovalContext | None = None,
    ) -> bool:
        """Check a one-use Lite grant or attach a non-blocking review offer."""
        if tool_def.name in self._approved_tools:
            logger.debug("Tool '%s' already pre-approved", tool_def.name)
            return True

        if context is not None:
            from wairu.sessions.coding_receipts import local_edit
            from wairu.sessions.mutation_preview import bind_mutation_revision

            preview = context.preview
            review_arguments = context.review_arguments
            if local_edit(tool_def):
                if preview is None or preview.error or preview.proposed_revision is None:
                    detail = preview.error if preview and preview.error else "target or revision unavailable"
                    context.pending_offer = {
                        "tool_name": tool_def.name,
                        "arguments": arguments,
                        "review_error": f"Could not prepare the file edit for review: {detail}",
                    }
                    return False
                review_arguments = bind_mutation_revision(arguments, preview)
            context.pending_offer = self._deferred_tool_approvals.review(
                tool_def, arguments, preview, review_arguments,
            )
            if context.pending_offer is None:
                context.approved_arguments_sha256 = contract_digest(arguments)
                return True

        desc = (
            f"Tool '{tool_def.name}' (risk={tool_def.risk_level}) "
            f"requests approval.\n"
            f"Arguments: {arguments}"
        )

        # Fire a non-blocking escalation for logging/notification only.
        # We do NOT use wait_for_response=True here because there is no
        # handler wired to call respond() — the original code blocked for
        # up to 300 s with nobody to answer.
        if self._escalation_manager is not None:
            try:
                level = getattr(self, "_escalation_level_action", None)
                reason = getattr(self, "_escalation_reason_approval", None)

                if level is None or reason is None:
                    try:
                        from llmcore.autonomous.escalation import (
                            EscalationLevel,
                            EscalationReason,
                        )

                        level = EscalationLevel.ACTION
                        reason = EscalationReason.APPROVAL_NEEDED
                    except ImportError:
                        pass

                kwargs: dict[str, Any] = {
                    "title": f"Approve tool: {tool_def.name}",
                    "message": desc,
                    "wait_for_response": False,  # non-blocking!
                }
                if level is not None:
                    kwargs["level"] = level
                if reason is not None:
                    kwargs["reason"] = reason

                await self._escalation_manager.escalate(**kwargs)
            except Exception as e:
                logger.warning("Escalation fire failed for tool %s: %s", tool_def.name, e)
        elif context is not None and context.pending_offer and context.pending_offer.get("request_id"):
            logger.debug("Tool %s is awaiting operator review", tool_def.name)
        else:
            logger.warning(
                "Tool %s requires approval but no escalation manager configured — denying",
                tool_def.name,
            )

        # Deny for now — the iteration result will carry
        # ``pending_tool_approval`` so the UI layer can prompt.
        return False

    def _render_iteration_prompt(self, augmentation: str, *, include_plan: bool = True) -> str:
        plan_block = ""
        if include_plan and self._plan:
            plan_text = "\n".join(f"  {i + 1}. {step}" for i, step in enumerate(self._plan))
            plan_block = f"Current plan:\n{plan_text}\n\n"
        return self._require_grimoire_runtime().render(
            "wairu/fly/iteration",
            augmentation_section=f"{augmentation}\n\n" if augmentation else "",
            goal=self.goal,
            iteration=str(self._iteration),
            max_iterations=str(self.max_iterations),
            plan_block=plan_block,
        )

    async def _build_system_prompt(self, *, include_synthesized: bool = True) -> str:
        """Build the system prompt, using ContextSynthesizer if available.

        The static base text is the ``wairu/fly/system`` spell rendered
        through the shared runtime with the control tokens from
        :mod:`wairu.sessions.signals` (W2 — a user overlay can override it).
        Dynamic blocks (context synthesis, persona overlay, project context,
        tools, procedural hints) stay code-composed so an overlay can never
        silently drop them.
        """
        static_prompt = self._require_grimoire_runtime().render_system(
            "wairu/fly/system",
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
        )

        prompt = static_prompt

        # Context synthesis
        if include_synthesized and self._context_synthesizer is not None:
            try:
                ctx = await self._context_synthesizer.synthesize(
                    current_task=self.goal,
                )
                if ctx and hasattr(ctx, "content") and ctx.content:
                    synthesized = ctx.content
                    logger.debug(
                        "ContextSynthesizer produced %d tokens (%.0f%% utilization)",
                        getattr(ctx, "total_tokens", 0),
                        getattr(ctx, "utilization", 0.0) * 100,
                    )
                    prompt = f"{static_prompt}\n\n--- Context ---\n{synthesized}"
            except Exception as e:
                logger.warning(f"ContextSynthesizer failed, using static prompt: {e}")

        # F7: active persona overlay (system_prompt / grimoire spell).
        persona_section = self._persona_prompt_section()
        if persona_section:
            prompt += f"\n\n{persona_section}"

        # F3: project context (WAIRU.md), loaded once at initialization.
        if self._project_context_block:
            prompt += f"\n\n{self._project_context_block}"

        # Append plugin tools summary (shared formatter with REPL mode)
        if self._plugin_registry is not None:
            try:
                from wairu.plugins.registry import format_tools_for_prompt

                tools_block = format_tools_for_prompt(self._plugin_registry.get_all_tools())
                if tools_block:
                    prompt += f"\n\n{tools_block}"
            except Exception as e:
                logger.debug(f"Failed to append plugin tools to prompt: {e}")

        grimoire_context = self._format_grimoire_procedural_prompt_context()
        if grimoire_context:
            prompt += f"\n\n{grimoire_context}"

        return prompt

    def _format_grimoire_procedural_prompt_context(self) -> str:
        """Format optional Grimoire procedural hints for the system prompt."""
        selector = self._grimoire_procedural_selector
        selection = self._grimoire_procedural_selection
        if selector is None or selection is None:
            return ""

        config = getattr(selector, "config", None)
        if config is not None and not bool(getattr(config, "prompt_context", True)):
            return ""

        formatter = getattr(selector, "format_prompt_context", None)
        if not callable(formatter):
            return ""

        try:
            return str(formatter(selection) or "")
        except Exception as e:
            logger.debug("Failed to format Grimoire procedural context: %s", e)
            return ""

    # ------------------------------------------------------------------
    # Plan, status & cleanup
    # ------------------------------------------------------------------

    async def get_plan(self) -> list[dict]:
        """
        Get the execution plan, optionally using LLM to generate it.

        Returns:
            List of plan steps
        """
        if self._llmcore is not None:
            try:
                plan_prompt = (
                    f"Create a concise 3-7 step action plan for this goal:\n\n"
                    f"Goal: {self.goal}\n\n"
                    f"You have these capabilities:\n"
                    f"- list_dir / glob / grep: explore files and search contents\n"
                    f"- read_file_lines / patch_file: read and edit files\n"
                    f"- run_command: execute shell commands (curl, python3, git, etc.)\n"
                    f"- web_search / web_fetch: search and read the web\n\n"
                    f"Each step must be a specific, actionable task — not a generic "
                    f"placeholder like 'analyze goal' or 'verify results'.\n"
                    f"For information retrieval tasks, include steps for fetching data "
                    f"(e.g., 'web_search for recent RLHF papers').\n\n"
                    f"Respond with numbered steps only, one per line."
                )

                async def _plan_chat() -> Any:
                    return await self._llmcore.chat(
                        message=plan_prompt,
                        session_id=f"plan-{self.session_id}",
                        provider_name=self.provider,
                        model_name=self.model,
                        enable_rag=False,
                        save_session=False,
                    )

                # R-1: retry transient/rate-limit failures at the network edge.
                response = await retry_call(_plan_chat, policy=self._resilience_policy())

                response_text = str(response) if response else ""
                # Parse numbered steps
                steps = []
                for line in response_text.strip().split("\n"):
                    line = line.strip()
                    if line and (line[0].isdigit() or line.startswith("-")):
                        # Remove numbering prefix
                        clean = line.lstrip("0123456789.-) ").strip()
                        if clean:
                            steps.append({"description": clean})
                            self._plan.append(clean)

                if steps:
                    return steps

            except Exception as e:
                logger.warning(f"LLM plan generation failed: {e}")

        # Fallback: generic plan with enough steps to prevent premature
        # completion.  The verification round mechanism in the proactive
        # solver provides additional safety, but a better fallback plan
        # gives the model more room to work.
        return [
            {
                "description": "Analyze the goal and determine what information or actions are needed"
            },
            {"description": "Identify available tools and determine the best approach"},
            {
                "description": "Execute the primary action (fetch data, run command, write code, etc.)"
            },
            {"description": "Process and interpret the results"},
            {"description": "If results are incomplete, try an alternative approach"},
            {"description": "Formulate a clear, complete answer for the user"},
            {
                "description": "Verify the answer addresses the original goal and report GOAL_COMPLETE"
            },
        ]

    def get_goal_status(self) -> Optional[dict]:
        """Get current goal status from GoalManager.

        Returns:
            Dict with goal progress info, or None if GoalManager is not available.
        """
        if self._goal_manager is None:
            return None

        try:
            # Synchronous access to cached state
            return {
                "goal": self.goal,
                "iteration": self._iteration,
                "total_cost": self._total_cost,
                "execution_engine": self._execution_engine,
                "requested_execution_engine": self._requested_execution_engine,
                "has_darwin_manager": self._darwin_manager is not None,
                "darwin_registered_tool_count": self._darwin_registered_tool_count,
                "has_darwin_observability": self._darwin_observability is not None,
                "has_grimoire": self._grimoire is not None,
                "has_grimoire_prompt_registry": self._grimoire_prompt_registry is not None,
                "grimoire_registered_rune_count": self._grimoire_registered_rune_count,
                "has_grimoire_procedural_selection": (
                    self._grimoire_procedural_selection is not None
                ),
                "grimoire_procedural_spell_count": len(
                    getattr(self._grimoire_procedural_selection, "spells", ()) or ()
                ),
                "grimoire_procedural_tool_count": len(
                    getattr(self._grimoire_procedural_selection, "tools", ()) or ()
                ),
                "has_semantiscan_memory_backend": self._memory_backend is not None,
                "has_synthesizer": self._context_synthesizer is not None,
                "has_resource_monitor": self._resource_monitor is not None,
                "has_escalation_manager": self._escalation_manager is not None,
            }
        except Exception:
            return None

    def get_plugin_tools(self) -> list:
        """Get all tools from enabled plugins.

        Returns:
            List of :class:`~wairu.plugins.base.ToolDefinition` objects,
            or empty list if no registry is available.
        """
        if self._plugin_registry is None:
            return []
        try:
            return self._plugin_registry.get_all_tools()
        except Exception:
            return []

    def get_plugin_heartbeat_tasks(self) -> list:
        """Collect heartbeat tasks from all enabled plugins.

        Iterates enabled plugins and calls ``get_heartbeat_tasks()`` on
        each, returning a flat list of
        :class:`~llmcore.autonomous.heartbeat.HeartbeatTask` objects.

        Returns:
            List of HeartbeatTask objects, or empty list.
        """
        if self._plugin_registry is None:
            return []
        tasks: list = []
        try:
            for plugin in self._plugin_registry.get_enabled():
                try:
                    plugin_tasks = plugin.get_heartbeat_tasks()
                    if plugin_tasks:
                        tasks.extend(plugin_tasks)
                except Exception as e:
                    logger.debug("Plugin %s heartbeat tasks failed: %s", plugin.name, e)
        except Exception:
            pass
        return tasks

    def approve_tool(self, tool_name: str) -> None:
        """Explicitly grant session-wide pre-approval from application code.

        Once approved, subsequent invocations of *tool_name* within this
        session will be executed without prompting.

        Args:
            tool_name: The registered tool name (e.g. ``"run_command"``).
        """
        self._approved_tools.add(tool_name)
        logger.info("Tool '%s' pre-approved for this session", tool_name)

    def approve_pending_tool(self, offer: dict[str, Any]) -> bool:
        """Authorize one matching retry of the displayed invocation."""
        return self._deferred_tool_approvals.approve(offer)

    def get_darwin_state_snapshot(self) -> Optional[dict[str, Any]]:
        """Return the latest JSON-safe Darwin state snapshot for persistence."""
        if self._agent_state is None:
            return None
        return self._darwin_agent_state_snapshot({"agent_state": self._agent_state})

    async def _capture_episode(self) -> None:
        """Store ONE episodic memory summarizing this fly run (F6).

        Structured concatenation only (no LLM summarization in the MVP):
        the goal, the last response as the outcome snippet, plus tools used
        and iteration count.  Fires at most once; every failure degrades
        silently (long-term memory must never break session teardown).
        """
        if self._episode_captured:
            return
        self._episode_captured = True
        try:
            from wairu.long_term_memory import capture_episode, long_term_memory_from_registry

            memory = await long_term_memory_from_registry(self._plugin_registry)
            if memory is None:
                return
            stored = await capture_episode(
                memory,
                goal=self.goal,
                outcome=self._last_response,
                tools_used=sorted(self._tools_used),
                session_id=f"fly-{self.session_id}",
                turn_count=self._iteration,
            )
            if stored:
                logger.info("Stored episodic memory for fly session %s", self.session_id)
        except Exception as e:
            logger.debug("Episodic memory capture skipped: %s", e)

    async def close(self) -> None:
        """Clean up all resources."""
        # F6: store one episodic long-term memory for this run (no-op unless
        # [wairu.memory] long_term is enabled and >= 1 iteration ran).  Must
        # run before plugin shutdown — the memory plugin owns the service.
        await self._capture_episode()

        # Stop ResourceMonitor background task
        if self._resource_monitor is not None:
            try:
                await self._resource_monitor.stop()
            except Exception as e:
                logger.debug(f"Error stopping ResourceMonitor: {e}")
            self._resource_monitor = None

        # Disconnect MCP servers (F1) and release Grimoire rune sources (F8)
        for source in (*self._mcp_sources, *getattr(self, "_grimoire_sources", [])):
            try:
                await source.close()
            except Exception as e:
                logger.debug(f"Error closing tool source {source!r}: {e}")
        self._mcp_sources = []
        self._grimoire_sources = []

        # Shutdown plugins
        if self._plugin_registry is not None:
            try:
                await self._plugin_registry.notify_session_end(self.session_id)
                await self._plugin_registry.shutdown()
            except Exception as e:
                logger.debug(f"Error shutting down PluginRegistry: {e}")
            self._plugin_registry = None

        # Close Semantiscan facade
        if self._semantiscan_api is not None:
            try:
                await self._semantiscan_api.close()
            except Exception as e:
                logger.debug(f"Error closing SemantiscanAPI (safe to ignore): {e}")
            self._semantiscan_api = None
            self._memory_backend = None

        # Close Darwin observability bridge before closing shared LLMCore.
        if self._darwin_observability is not None:
            try:
                await self._darwin_observability.close()
            except Exception as e:
                logger.debug(f"Error closing Darwin observability (safe to ignore): {e}")
            self._darwin_observability = None
            self._darwin_observability_sink = None
            self._darwin_observability_cursor = 0

        # Close LLMCore
        if self._llmcore is not None:
            try:
                await self._llmcore.close()
            except Exception as e:
                logger.debug(f"Error closing LLMCore (safe to ignore): {e}")
            self._llmcore = None

        # Clear references
        self._tool_dispatcher = None
        self._goal_manager = None
        self._context_synthesizer = None
        self._recent_source = None
        self._escalation_manager = None
        self._memory_backend = None


__all__ = ["AutonomousSession", "SessionManager"]
