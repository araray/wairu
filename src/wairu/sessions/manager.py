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

import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from wairu.sessions.tool_dispatch import (
    convert_tools_to_llmcore,
    execute_tool,
    extract_tool_calls,
    find_tool_handler,
    format_tool_results_as_message,
)

logger = logging.getLogger(__name__)

# Reasoning models (Qwen3, DeepSeek-R1, etc.) wrap chain-of-thought
# inside <think>…</think> tags.  These must be stripped before checking
# for control signals (GOAL_COMPLETE, NEEDS_ESCALATION) to avoid
# false positives from the model's internal reasoning mentioning them.
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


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

        Returns:
            AutonomousSession instance
        """
        session_id = str(uuid.uuid4())[:8]

        session = AutonomousSession(
            session_id=session_id,
            goal=goal,
            provider=provider,
            model=model,
            max_iterations=max_iterations,
            max_cost_usd=max_cost_usd,
            deadline=deadline,
            manager=self,
        )

        await session.initialize()

        # Save session metadata
        await self._save_session_metadata(
            session_id,
            {
                "type": "autonomous",
                "goal": goal,
                "provider": provider,
                "model": model,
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

        with open(session_file, "w") as f:
            json.dump(metadata, f, indent=2)

    async def _load_goals_from_file(self) -> list[dict]:
        """Load goals from file."""
        if not self._goals_file.exists():
            return []

        try:
            with open(self._goals_file) as f:
                data = json.load(f)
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

        with open(self._goals_file, "w") as f:
            json.dump({"goals": goals}, f, indent=2)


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
    ):
        self.session_id = session_id
        self.goal = goal
        self.provider = provider
        self.model = model
        self.max_iterations = max_iterations
        self.max_cost_usd = max_cost_usd
        self.deadline = deadline
        self._manager = manager

        # Runtime state
        self._iteration = 0
        self._total_cost = 0.0
        self._llmcore: Optional[Any] = None
        self._cognitive_cycle: Optional[Any] = None
        self._agent_state: Optional[Any] = None
        self._plan: list[str] = []

        # Autonomous infrastructure (all optional, initialised in initialize())
        self._goal_manager: Optional[Any] = None
        self._context_synthesizer: Optional[Any] = None
        self._resource_monitor: Optional[Any] = None
        self._escalation_manager: Optional[Any] = None
        self._recent_source: Optional[Any] = None
        self._current_subgoal: Optional[Any] = None
        self._plugin_registry: Optional[Any] = None

        # Tool approval whitelist — populated by ``approve_tool()`` when
        # the user grants permission through the escalation UI.
        self._approved_tools: set[str] = set()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Initialize the autonomous session with LLMCore and cognitive components.

        Attempts to set up each autonomous infrastructure component in order.
        Failures are logged but non-fatal — the session will degrade
        gracefully to a simple LLMCore.chat() loop.
        """
        try:
            from llmcore.models import AgentState

            self._agent_state = AgentState(goal=self.goal)
            logger.info(f"Initialized autonomous session with goal: {self.goal[:50]}...")
        except ImportError as e:
            logger.warning(f"llmcore not fully available: {e}")

        # 1. Initialize LLMCore for actual LLM calls
        await self._init_llmcore()

        # 2. Initialize GoalManager for goal decomposition + progress
        await self._init_goal_manager()

        # 3. Initialize ContextSynthesizer for multi-source context assembly
        await self._init_context_synthesizer()

        # 4. Initialize ResourceMonitor for constraint enforcement
        await self._init_resource_monitor()

        # 5. Initialize EscalationManager for human-decision routing
        await self._init_escalation_manager()

        # 6. Initialize PluginRegistry for tool discovery
        await self._init_plugin_registry()

    async def _init_llmcore(self) -> None:
        """Initialize LLMCore for LLM calls."""
        try:
            from llmcore.api import LLMCore

            config_overrides = {}
            if self.provider:
                config_overrides["llmcore.default_provider"] = self.provider
            if self.model:
                config_overrides["llmcore.default_model"] = self.model

            config_path = str(self._manager.config_path) if self._manager.config_path else None
            self._llmcore = await LLMCore.create(
                config_file_path=config_path,
                config_overrides=config_overrides if config_overrides else None,
            )
            logger.info("LLMCore initialized for autonomous session")
        except ImportError as e:
            logger.warning(f"llmcore not available for autonomous mode: {e}")
        except Exception as e:
            logger.warning(f"Failed to initialize LLMCore for autonomous mode: {e}")

    async def _init_goal_manager(self) -> None:
        """Initialize GoalManager for goal decomposition and tracking.

        Creates a GoalStore backed by a JSON file in the wairu data
        directory, then sets the primary goal (which may trigger LLM-
        powered decomposition if an LLM provider is available).
        """
        try:
            from llmcore.autonomous.goals import GoalManager, GoalStore

            goal_store_path = self._manager._data_dir / "llmcore_goals.json"
            store = GoalStore(str(goal_store_path))
            # Pass LLMCore as llm_provider so goal decomposition can work
            self._goal_manager = GoalManager(
                storage=store,
                llm_provider=self._llmcore,
            )
            await self._goal_manager.initialize()

            # Set the primary goal — don't auto-decompose by default
            # (decomposition requires an LLM call per sub-goal)
            try:
                await self._goal_manager.set_primary_goal(
                    self.goal,
                    auto_decompose=False,
                )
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

    async def _init_context_synthesizer(self) -> None:
        """Initialize ContextSynthesizer with goal and recent sources.

        Registers:
          - GoalContextSource  (priority 100) — if GoalManager is available
          - RecentContextSource (priority 80) — always, for conversation history
        """
        try:
            from llmcore.context.sources.recent import RecentContextSource
            from llmcore.context.synthesis import ContextSynthesizer

            self._context_synthesizer = ContextSynthesizer(max_tokens=100_000)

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

        except ImportError:
            logger.debug("ContextSynthesizer not available (llmcore.context not installed)")
        except Exception as e:
            logger.info(f"ContextSynthesizer init skipped: {e}")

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

            registry = PluginRegistry(auto_enable_builtin=True)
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

    # ------------------------------------------------------------------
    # Iteration loop
    # ------------------------------------------------------------------

    async def run_iteration(self, prompt_augmentation: str = "") -> dict:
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

        # Use LLMCore for real reasoning if available
        if self._llmcore is not None:
            result = await self._run_llmcore_iteration(
                prompt_augmentation=prompt_augmentation,
            )
        else:
            # Fallback: stub iteration (no LLM available)
            logger.warning("LLMCore unavailable, running stub iteration")
            result = {
                "iteration": self._iteration,
                "phase": "stub",
                "response": "",
                "goal_complete": self._iteration >= self.max_iterations,
                "needs_escalation": False,
                "cost": 0.0,
            }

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
                    await self._resource_monitor.wait_for_resources(timeout=60)
                except TimeoutError:
                    return "Resource constraints exceeded (CPU/memory/cost)"
            if self._resource_monitor.should_throttle():
                return "Throttling due to resource pressure"
        except Exception as e:
            logger.debug(f"Resource check failed (non-fatal): {e}")

        return None

    async def _post_iteration(self, result: dict) -> None:
        """Post-iteration bookkeeping: update goals, recent context, resources."""
        response_text = result.get("response") or ""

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

    async def _run_llmcore_iteration(self, prompt_augmentation: str = "") -> dict:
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
        # Build system prompt — use synthesizer if available
        system_prompt = await self._build_system_prompt()

        iteration_prompt = (
            f"Goal: {self.goal}\n\nIteration: {self._iteration} of {self.max_iterations}\n"
        )

        # Prepend solver augmentation if provided
        if prompt_augmentation:
            iteration_prompt = f"{prompt_augmentation}\n\n{iteration_prompt}"

        if self._plan:
            plan_text = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(self._plan))
            iteration_prompt += f"Current plan:\n{plan_text}\n\n"

        iteration_prompt += (
            "Analyze the goal and decide what action to take next. "
            "If tools are available, call the appropriate tool. "
            "Be specific and actionable."
        )

        # ── Gather native tools ──────────────────────────────────────
        wairu_tools: list[Any] = []
        llmcore_tools: list[Any] | None = None
        if self._plugin_registry is not None:
            try:
                wairu_tools = self._plugin_registry.get_all_tools()
                if wairu_tools:
                    llmcore_tools = convert_tools_to_llmcore(wairu_tools)
                    logger.debug(
                        "Passing %d native tools to LLMCore",
                        len(llmcore_tools),
                    )
            except Exception as e:
                logger.debug("Tool conversion failed (non-fatal): %s", e)

        try:
            response = await self._llmcore.chat(
                message=iteration_prompt,
                session_id=f"fly-{self.session_id}",
                system_message=system_prompt,
                provider_name=self.provider,
                model_name=self.model,
                enable_rag=False,
                save_session=True,
                tools=llmcore_tools,
            )

            response_text = str(response) if response else ""

            # ── Tool dispatch loop ───────────────────────────────────
            # Inspect raw response for tool_calls.  If present, execute
            # them and feed results back for a follow-up LLM turn.
            # Limit rounds to prevent runaway tool loops.
            max_tool_rounds = 5
            tools_executed: list[dict[str, Any]] = []
            pending_approvals: list[dict[str, Any]] = []

            for _round in range(max_tool_rounds):
                raw: dict[str, Any] | None = None
                if hasattr(self._llmcore, "get_last_raw_response"):
                    try:
                        raw = self._llmcore.get_last_raw_response(f"fly-{self.session_id}")
                    except Exception:
                        raw = None
                    # Guard against mock objects returning coroutines
                    if raw is not None and not isinstance(raw, dict):
                        raw = None
                tool_calls = extract_tool_calls(raw)

                if not tool_calls:
                    break  # LLM produced a final text response

                round_results: list[dict[str, Any]] = []
                for call in tool_calls:
                    tool_def = find_tool_handler(call["name"], wairu_tools)
                    if tool_def is None:
                        logger.warning("LLM called unknown tool: %s", call["name"])
                        round_results.append(
                            {
                                "tool_name": call["name"],
                                "call_id": call["id"],
                                "success": False,
                                "result": None,
                                "error": f"Unknown tool: {call['name']}",
                            }
                        )
                        continue

                    # HITL approval for high-risk tools
                    if tool_def.requires_approval:
                        approved = await self._request_tool_approval(
                            tool_def,
                            call["arguments"],
                        )
                        if not approved:
                            pending_approvals.append(
                                {
                                    "tool_name": call["name"],
                                    "risk_level": str(getattr(tool_def, "risk_level", "unknown")),
                                    "arguments": call["arguments"],
                                }
                            )
                            round_results.append(
                                {
                                    "tool_name": call["name"],
                                    "call_id": call["id"],
                                    "success": False,
                                    "result": None,
                                    "error": "Tool execution denied — awaiting user approval",
                                }
                            )
                            continue

                    logger.info(
                        "Executing tool: %s(%s)",
                        call["name"],
                        ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items()),
                    )
                    exec_result = await execute_tool(tool_def, call["arguments"])
                    if exec_result.get("success"):
                        logger.info(
                            "Tool %s result:\n%s",
                            call["name"],
                            exec_result.get("result", ""),
                        )
                    else:
                        logger.warning(
                            "Tool %s failed: %s",
                            call["name"],
                            exec_result.get("error", "unknown error"),
                        )
                    round_results.append(
                        {
                            "tool_name": call["name"],
                            "call_id": call["id"],
                            **exec_result,
                        }
                    )
                    tools_executed.append(round_results[-1])

                # If ALL tool calls in this round were denied pending
                # approval (and none actually executed), break out of the
                # tool loop WITHOUT feeding the denial errors back to the
                # LLM.  Feeding denial errors poisons the session history
                # — the model learns "tools get denied" and stops trying,
                # repeating NEEDS_ESCALATION in plain text forever.
                #
                # The pending_approvals list is surfaced to the fly-loop
                # UI, which prompts the user and calls approve_tool().
                # On the next iteration the tool is whitelisted and the
                # LLM (seeing no denial in history) will call it again.
                any_succeeded = any(r.get("success") for r in round_results)
                if not any_succeeded and pending_approvals:
                    logger.info(
                        "All tool calls pending approval — skipping "
                        "feedback to avoid session-history poisoning"
                    )
                    break

                # Feed results back to the LLM.
                # IMPORTANT: Do NOT pass tools= here.  The model already
                # made a native tool call in this round; we're feeding
                # the execution result back as a user-role message.  If
                # we pass tools= again, the model stays in "tool-calling
                # mode" and may ignore the result text (protocol expects
                # tool-role messages that llmcore doesn't yet support).
                # Omitting tools= forces the model to process the result
                # as regular text and produce a text response.  If the
                # model needs more tools, it says so in text, and the
                # next outer iteration handles it.
                results_msg = format_tool_results_as_message(round_results)
                response = await self._llmcore.chat(
                    message=results_msg,
                    session_id=f"fly-{self.session_id}",
                    system_message=system_prompt,
                    provider_name=self.provider,
                    model_name=self.model,
                    enable_rag=False,
                    save_session=True,
                )
                response_text = str(response) if response else ""

            # ── Cost tracking ────────────────────────────────────────
            cost = 0.0
            total_tokens = 0
            pricing_available = True
            try:
                info = self._llmcore.get_last_interaction_context_info(f"fly-{self.session_id}")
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

            # Check for completion/escalation signals in response.
            # Strip <think>…</think> blocks first so that reasoning
            # model chain-of-thought mentioning "GOAL_COMPLETE" or
            # "NEEDS_ESCALATION" does not trigger false positives.
            signal_text = _THINK_RE.sub("", response_text).strip()
            goal_complete = "GOAL_COMPLETE" in signal_text.upper()
            needs_escalation = "NEEDS_ESCALATION" in signal_text.upper()
            escalation_msg = ""
            if needs_escalation:
                parts = signal_text.split("NEEDS_ESCALATION:", 1)
                if len(parts) > 1:
                    escalation_msg = parts[1].strip()

            # If any tool was denied pending approval, escalate so the
            # UI layer can prompt the user and call approve_tool().
            if pending_approvals:
                needs_escalation = True
                tool_names = ", ".join(pa["tool_name"] for pa in pending_approvals)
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
                "pricing_available": pricing_available,
                "tools_executed": tools_executed,
            }
            if pending_approvals:
                result_dict["pending_tool_approval"] = pending_approvals
            return result_dict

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
            }

    async def _request_tool_approval(
        self,
        tool_def: Any,
        arguments: dict[str, Any],
    ) -> bool:
        """Request HITL approval for a tool that requires it.

        If the tool has already been pre-approved via :meth:`approve_tool`,
        returns ``True`` immediately.  Otherwise fires a non-blocking
        escalation (for logging/notification) and returns ``False`` so the
        caller can surface the approval requirement in the iteration result.

        The fly command detects the ``pending_tool_approval`` key in the
        result, prompts the user, and calls :meth:`approve_tool` if
        granted — the LLM will typically re-invoke the tool on the next
        iteration and the pre-approval whitelist will let it through.

        Args:
            tool_def: The ToolDefinition requiring approval.
            arguments: The arguments the LLM wants to pass.

        Returns:
            True if approved (pre-approved), False otherwise.
        """
        # Fast path: already approved for this session
        if tool_def.name in self._approved_tools:
            logger.debug("Tool '%s' already pre-approved", tool_def.name)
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
        else:
            logger.warning(
                "Tool %s requires approval but no escalation manager configured — denying",
                tool_def.name,
            )

        # Deny for now — the iteration result will carry
        # ``pending_tool_approval`` so the UI layer can prompt.
        return False

    async def _build_system_prompt(self) -> str:
        """Build the system prompt, using ContextSynthesizer if available.

        Falls back to the static prompt when the synthesizer is not
        initialised or fails.  Plugin tools are appended when available.
        """
        static_prompt = (
            "You are an autonomous AI agent executing a goal. "
            "Analyze the goal, reason about the next step, and take action.\n\n"
            "RULES:\n"
            "- Work through each plan step before moving on.\n"
            "- Only say 'GOAL_COMPLETE' when ALL plan steps have been executed "
            "and verified AND you have provided a concrete answer or result. "
            "Do NOT declare completion prematurely.\n"
            "- If you need human input, say 'NEEDS_ESCALATION: <reason>'.\n"
            "- If tools are available, invoke them — do not just describe "
            "what you would do.\n\n"
            "RESOURCEFULNESS:\n"
            "- The 'run_command' tool gives you full shell access. Use it "
            "creatively: curl/wget for HTTP requests, python3 for scripts, "
            "pip install for packages, etc.\n"
            "- If the task requires information from the internet, use "
            "curl to query public APIs or fetch web pages.\n"
            "- If no specialized tool exists for a task, write and run a "
            "script via run_command.\n\n"
            "COMPLETION:\n"
            "- When you have the answer, present it clearly and concisely "
            "to the user, then say GOAL_COMPLETE.\n"
            "- If you genuinely cannot accomplish the goal after exhausting "
            "available approaches, explain what you tried, why it failed, "
            "and say GOAL_COMPLETE with your best available answer."
        )

        prompt = static_prompt

        # Context synthesis
        if self._context_synthesizer is not None:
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

        # Append plugin tools summary
        if self._plugin_registry is not None:
            try:
                tools = self._plugin_registry.get_all_tools()
                if tools:
                    tool_lines = []
                    for t in tools:
                        params = ", ".join(
                            f"{k}: {v.get('type', 'string')}" for k, v in t.parameters.items()
                        )
                        tool_lines.append(f"  - {t.name}({params}): {t.description}")
                    prompt += (
                        "\n\n--- Available Tools ---\n"
                        + "\n".join(tool_lines)
                        + "\n\nYou MUST call these tools to perform actions. "
                        "Do NOT merely describe what you would do — invoke the "
                        "appropriate tool function to execute the action."
                    )
            except Exception as e:
                logger.debug(f"Failed to append plugin tools to prompt: {e}")

        return prompt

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
                response = await self._llmcore.chat(
                    message=(
                        f"Create a concise 3-7 step action plan for this goal:\n\n"
                        f"Goal: {self.goal}\n\n"
                        f"You have these capabilities:\n"
                        f"- run_command: execute shell commands (curl, wget, python3, etc.)\n"
                        f"- read_file / write_file: file system access\n"
                        f"- analyze_code: code analysis\n\n"
                        f"Each step must be a specific, actionable task — not a generic "
                        f"placeholder like 'analyze goal' or 'verify results'.\n"
                        f"For information retrieval tasks, include steps for fetching data "
                        f"(e.g., 'Use curl to query weather API for Porto Alegre').\n\n"
                        f"Respond with numbered steps only, one per line."
                    ),
                    session_id=f"plan-{self.session_id}",
                    provider_name=self.provider,
                    model_name=self.model,
                    enable_rag=False,
                    save_session=False,
                )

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
        """Grant pre-approval for a tool that requires HITL confirmation.

        Once approved, subsequent invocations of *tool_name* within this
        session will be executed without prompting.

        Args:
            tool_name: The registered tool name (e.g. ``"run_command"``).
        """
        self._approved_tools.add(tool_name)
        logger.info("Tool '%s' pre-approved for this session", tool_name)

    async def close(self) -> None:
        """Clean up all resources."""
        # Stop ResourceMonitor background task
        if self._resource_monitor is not None:
            try:
                await self._resource_monitor.stop()
            except Exception as e:
                logger.debug(f"Error stopping ResourceMonitor: {e}")
            self._resource_monitor = None

        # Shutdown plugins
        if self._plugin_registry is not None:
            try:
                await self._plugin_registry.notify_session_end(self.session_id)
                await self._plugin_registry.shutdown()
            except Exception as e:
                logger.debug(f"Error shutting down PluginRegistry: {e}")
            self._plugin_registry = None

        # Close LLMCore
        if self._llmcore is not None:
            try:
                await self._llmcore.close()
            except Exception as e:
                logger.debug(f"Error closing LLMCore (safe to ignore): {e}")
            self._llmcore = None

        # Clear references
        self._goal_manager = None
        self._context_synthesizer = None
        self._recent_source = None
        self._escalation_manager = None


__all__ = ["AutonomousSession", "SessionManager"]
