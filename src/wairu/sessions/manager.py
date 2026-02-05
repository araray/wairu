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

from wairu.exceptions import SessionError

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
    tracking progress and handling iterations.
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
        self._cognitive_cycle: Optional[Any] = None
        self._agent_state: Optional[Any] = None

    async def initialize(self) -> None:
        """Initialize the autonomous session."""
        try:
            from llmcore.models import AgentState

            # AgentState requires 'goal' field
            self._agent_state = AgentState(
                goal=self.goal,
            )

            logger.info(f"Initialized autonomous session with goal: {self.goal[:50]}...")

        except ImportError as e:
            logger.warning(f"llmcore not fully available: {e}")

    async def run_iteration(self) -> dict:
        """
        Run one iteration of the cognitive cycle.

        Returns:
            Dictionary with iteration results
        """
        self._iteration += 1

        # Simulate iteration for now (full implementation would use CognitiveCycle)
        result = {
            "iteration": self._iteration,
            "phase": "processing",
            "goal_complete": self._iteration >= self.max_iterations,
            "needs_escalation": False,
            "cost": 0.001,  # Simulated cost
        }

        self._total_cost += result["cost"]

        return result

    async def get_plan(self) -> list[dict]:
        """
        Get the execution plan.

        Returns:
            List of plan steps
        """
        # Return a simulated plan
        return [
            {"description": "Analyze goal and decompose into sub-tasks"},
            {"description": "Execute sub-tasks in order"},
            {"description": "Verify results and iterate if needed"},
            {"description": "Report completion or escalate issues"},
        ]


__all__ = ["SessionManager", "AutonomousSession"]
