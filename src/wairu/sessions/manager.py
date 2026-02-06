"""
Wairu Session Manager

Manages session lifecycle for both interactive and autonomous modes:
- Session creation and restoration
- Goal management
- State persistence
- Autonomous session handling
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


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
    tracking progress and handling iterations. Uses LLMCore
    for actual LLM reasoning via the cognitive cycle.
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
        manager: SessionManager,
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

    async def initialize(self) -> None:
        """Initialize the autonomous session with LLMCore and cognitive components."""
        try:
            from llmcore.models import AgentState

            # AgentState requires 'goal' field
            self._agent_state = AgentState(
                goal=self.goal,
            )

            logger.info(f"Initialized autonomous session with goal: {self.goal[:50]}...")

        except ImportError as e:
            logger.warning(f"llmcore not fully available: {e}")

        # Initialize LLMCore for actual LLM calls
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

    async def run_iteration(self) -> dict:
        """
        Run one iteration of the cognitive cycle.

        Uses LLMCore.chat() for actual LLM reasoning about the goal.
        Falls back to a stub result if LLMCore is unavailable.

        Returns:
            Dictionary with iteration results including:
            - iteration: current iteration number
            - phase: current cognitive phase name
            - response: LLM response text (if available)
            - goal_complete: whether the goal appears complete
            - needs_escalation: whether human input is needed
            - cost: estimated cost for this iteration
        """
        self._iteration += 1

        # Use LLMCore for real reasoning if available
        if self._llmcore is not None:
            return await self._run_llmcore_iteration()

        # Fallback: stub iteration (no LLM available)
        logger.warning("LLMCore unavailable, running stub iteration")
        return {
            "iteration": self._iteration,
            "phase": "stub",
            "response": None,
            "goal_complete": self._iteration >= self.max_iterations,
            "needs_escalation": False,
            "cost": 0.0,
        }

    async def _run_llmcore_iteration(self) -> dict:
        """Run a real cognitive iteration using LLMCore.chat()."""
        # Build a reasoning prompt for this iteration
        system_prompt = (
            "You are an autonomous AI agent executing a goal. "
            "Analyze the goal, reason about the next step, and provide your "
            "assessment. If you believe the goal is complete, say 'GOAL_COMPLETE'. "
            "If you need human input, say 'NEEDS_ESCALATION: <reason>'."
        )

        iteration_prompt = (
            f"Goal: {self.goal}\n\nIteration: {self._iteration} of {self.max_iterations}\n"
        )

        if self._plan:
            plan_text = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(self._plan))
            iteration_prompt += f"Current plan:\n{plan_text}\n\n"

        iteration_prompt += (
            "Analyze the goal and describe what action you would take next. "
            "Be specific and actionable."
        )

        try:
            response = await self._llmcore.chat(
                message=iteration_prompt,
                session_id=f"fly-{self.session_id}",
                system_message=system_prompt,
                provider_name=self.provider,
                model_name=self.model,
                enable_rag=False,
                save_session=True,
            )

            response_text = str(response) if response else ""

            # Compute cost using model card pricing.  Returns $0 for local
            # models like Ollama that have no pricing data.
            cost = 0.0
            pricing_available = True
            try:
                info = self._llmcore.get_last_interaction_context_info(f"fly-{self.session_id}")
                if info and hasattr(info, "prompt_tokens") and hasattr(info, "completion_tokens"):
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

            # Check for completion/escalation signals in response
            goal_complete = "GOAL_COMPLETE" in response_text.upper()
            needs_escalation = "NEEDS_ESCALATION" in response_text.upper()
            escalation_msg = ""
            if needs_escalation:
                parts = response_text.split("NEEDS_ESCALATION:", 1)
                if len(parts) > 1:
                    escalation_msg = parts[1].strip()

            return {
                "iteration": self._iteration,
                "phase": "think",
                "response": response_text,
                "goal_complete": goal_complete,
                "needs_escalation": needs_escalation,
                "escalation_message": escalation_msg,
                "cost": cost,
                "pricing_available": pricing_available,
            }

        except Exception as e:
            logger.error(f"LLMCore iteration failed: {e}")
            return {
                "iteration": self._iteration,
                "phase": "error",
                "response": None,
                "goal_complete": False,
                "needs_escalation": True,
                "escalation_message": f"LLM call failed: {e}",
                "cost": 0.0,
            }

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
                        f"Create a concise 3-5 step plan for this goal:\n\n"
                        f"Goal: {self.goal}\n\n"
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

        # Fallback: generic plan
        return [
            {"description": "Analyze goal and decompose into sub-tasks"},
            {"description": "Execute sub-tasks in order"},
            {"description": "Verify results and iterate if needed"},
            {"description": "Report completion or escalate issues"},
        ]

    async def close(self) -> None:
        """Clean up LLMCore resources."""
        if self._llmcore is not None:
            try:
                await self._llmcore.close()
            except Exception as e:
                logger.debug(f"Error closing LLMCore (safe to ignore): {e}")
            self._llmcore = None


__all__ = ["AutonomousSession", "SessionManager"]
