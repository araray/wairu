# src/wairu/sessions/recovery.py
"""
Wairu Session Recovery

Provides checkpoint/restore capabilities for autonomous sessions.
State is periodically serialized to disk so sessions can be recovered
after crashes or restarts.

Checkpoint format:
    {
        "version": 1,
        "session_id": "...",
        "goal": "...",
        "iteration": N,
        "total_cost": 0.0,
        "total_tokens": 0,
        "provider": "...",
        "model": "...",
        "max_iterations": N,
        "max_cost_usd": N.N,
        "created_at": "ISO8601",
        "checkpoint_at": "ISO8601",
        "status": "running" | "paused" | "completed" | "failed",
        "goal_status": {...} | null,
        "conversation_summary": "...",
        "extra": {...}
    }
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wairu.sessions.checkpoint_metadata import build_checkpoint_extra

logger = logging.getLogger(__name__)

# Current checkpoint format version
CHECKPOINT_VERSION = 1


class SessionCheckpoint:
    """Represents a serializable snapshot of an autonomous session.

    Attributes:
        session_id: Unique session identifier.
        goal: The primary goal text.
        iteration: Current iteration count.
        total_cost: Accumulated cost in USD.
        total_tokens: Total tokens consumed.
        provider: LLM provider name.
        model: Model identifier.
        max_iterations: Maximum allowed iterations.
        max_cost_usd: Maximum allowed cost.
        created_at: When the session was created.
        checkpoint_at: When this checkpoint was taken.
        status: Current session status.
        goal_status: Optional goal manager state snapshot.
        conversation_summary: Brief summary of conversation so far.
        extra: Optional metadata for durable resume and diagnostics.
    """

    def __init__(
        self,
        session_id: str,
        goal: str,
        iteration: int = 0,
        total_cost: float = 0.0,
        total_tokens: int = 0,
        provider: str | None = None,
        model: str | None = None,
        max_iterations: int = 10,
        max_cost_usd: float = 10.0,
        created_at: str | None = None,
        checkpoint_at: str | None = None,
        status: str = "running",
        goal_status: dict[str, Any] | None = None,
        conversation_summary: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.session_id = session_id
        self.goal = goal
        self.iteration = iteration
        self.total_cost = total_cost
        self.total_tokens = total_tokens
        self.provider = provider
        self.model = model
        self.max_iterations = max_iterations
        self.max_cost_usd = max_cost_usd
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        self.checkpoint_at = checkpoint_at or datetime.now(timezone.utc).isoformat()
        self.status = status
        self.goal_status = goal_status
        self.conversation_summary = conversation_summary
        self.extra = dict(extra or {})

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint to a dictionary."""
        return {
            "version": CHECKPOINT_VERSION,
            "session_id": self.session_id,
            "goal": self.goal,
            "iteration": self.iteration,
            "total_cost": self.total_cost,
            "total_tokens": self.total_tokens,
            "provider": self.provider,
            "model": self.model,
            "max_iterations": self.max_iterations,
            "max_cost_usd": self.max_cost_usd,
            "created_at": self.created_at,
            "checkpoint_at": self.checkpoint_at,
            "status": self.status,
            "goal_status": self.goal_status,
            "conversation_summary": self.conversation_summary,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionCheckpoint:
        """Deserialize checkpoint from a dictionary.

        Args:
            data: Checkpoint dictionary (as read from JSON file).

        Returns:
            SessionCheckpoint instance.

        Raises:
            ValueError: If the checkpoint version is unsupported.
        """
        version = data.get("version", 0)
        if version != CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint version: {version} (expected {CHECKPOINT_VERSION})"
            )
        return cls(
            session_id=data["session_id"],
            goal=data["goal"],
            iteration=data.get("iteration", 0),
            total_cost=data.get("total_cost", 0.0),
            total_tokens=data.get("total_tokens", 0),
            provider=data.get("provider"),
            model=data.get("model"),
            max_iterations=data.get("max_iterations", 10),
            max_cost_usd=data.get("max_cost_usd", 10.0),
            created_at=data.get("created_at"),
            checkpoint_at=data.get("checkpoint_at"),
            status=data.get("status", "running"),
            goal_status=data.get("goal_status"),
            conversation_summary=data.get("conversation_summary", ""),
            extra=data.get("extra") if isinstance(data.get("extra"), dict) else {},
        )


class RecoveryManager:
    """Manages session checkpoint persistence and recovery.

    Checkpoints are stored as JSON files in the data directory:
        <data_dir>/checkpoints/<session_id>.json

    Args:
        data_dir: Base data directory for wairu.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or (Path.home() / ".local" / "share" / "wairu")
        self._checkpoint_dir = self._data_dir / "checkpoints"
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_dir(self) -> Path:
        """Path to the checkpoints directory."""
        return self._checkpoint_dir

    def _checkpoint_path(self, session_id: str) -> Path:
        """Get the file path for a session's checkpoint."""
        return self._checkpoint_dir / f"{session_id}.json"

    async def save_checkpoint(self, checkpoint: SessionCheckpoint) -> Path:
        """Save a session checkpoint to disk.

        Args:
            checkpoint: The checkpoint to save.

        Returns:
            Path to the saved checkpoint file.
        """
        checkpoint.checkpoint_at = datetime.now(timezone.utc).isoformat()
        path = self._checkpoint_path(checkpoint.session_id)

        try:
            data = json.dumps(checkpoint.to_dict(), indent=2)
            path.write_text(data, encoding="utf-8")
            logger.debug("Saved checkpoint for session %s", checkpoint.session_id)
        except Exception as e:
            logger.warning("Failed to save checkpoint for %s: %s", checkpoint.session_id, e)
            raise

        return path

    async def load_checkpoint(self, session_id: str) -> SessionCheckpoint | None:
        """Load a session checkpoint from disk.

        Args:
            session_id: The session identifier.

        Returns:
            SessionCheckpoint if found, None otherwise.
        """
        path = self._checkpoint_path(session_id)
        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            checkpoint = SessionCheckpoint.from_dict(data)
            logger.debug("Loaded checkpoint for session %s", session_id)
            return checkpoint
        except Exception as e:
            logger.warning("Failed to load checkpoint for %s: %s", session_id, e)
            return None

    async def remove_checkpoint(self, session_id: str) -> bool:
        """Remove a session checkpoint.

        Args:
            session_id: The session identifier.

        Returns:
            True if the checkpoint was removed, False if not found.
        """
        path = self._checkpoint_path(session_id)
        if path.exists():
            path.unlink()
            logger.debug("Removed checkpoint for session %s", session_id)
            return True
        return False

    async def list_checkpoints(self) -> list[SessionCheckpoint]:
        """List all available checkpoints.

        Returns:
            List of checkpoints, sorted by checkpoint_at (most recent first).
        """
        checkpoints = []
        for path in self._checkpoint_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                cp = SessionCheckpoint.from_dict(data)
                checkpoints.append(cp)
            except Exception as e:
                logger.debug("Skipping invalid checkpoint %s: %s", path.name, e)

        checkpoints.sort(key=lambda c: c.checkpoint_at or "", reverse=True)
        return checkpoints

    async def get_incomplete_sessions(self) -> list[SessionCheckpoint]:
        """Find sessions that were interrupted (status == 'running' or 'paused').

        Returns:
            List of incomplete checkpoints.
        """
        all_checkpoints = await self.list_checkpoints()
        return [cp for cp in all_checkpoints if cp.status in ("running", "paused")]

    async def mark_completed(self, session_id: str) -> None:
        """Mark a session checkpoint as completed.

        Args:
            session_id: The session identifier.
        """
        checkpoint = await self.load_checkpoint(session_id)
        if checkpoint:
            checkpoint.status = "completed"
            await self.save_checkpoint(checkpoint)

    async def mark_failed(self, session_id: str, reason: str = "") -> None:
        """Mark a session checkpoint as failed.

        Args:
            session_id: The session identifier.
            reason: Optional failure reason.
        """
        checkpoint = await self.load_checkpoint(session_id)
        if checkpoint:
            checkpoint.status = "failed"
            if reason:
                checkpoint.conversation_summary += f"\n[FAILED] {reason}"
            await self.save_checkpoint(checkpoint)


def create_checkpoint_from_session(
    session: Any,
    status: str = "running",
) -> SessionCheckpoint:
    """Create a checkpoint from an AutonomousSession instance.

    This function reads the session's current state and produces
    a serializable checkpoint. It accesses only documented attributes
    of AutonomousSession as defined in sessions/manager.py.

    Args:
        session: An AutonomousSession instance.
        status: Current status string.

    Returns:
        A SessionCheckpoint capturing the session's state.
    """
    goal_status = None
    try:
        goal_status = session.get_goal_status()
    except Exception:
        pass

    return SessionCheckpoint(
        session_id=getattr(session, "session_id", "unknown"),
        goal=getattr(session, "goal", ""),
        iteration=getattr(session, "_iteration", 0),
        total_cost=getattr(session, "_total_cost", 0.0),
        total_tokens=getattr(session, "_total_tokens", 0),
        provider=getattr(session, "_provider", None),
        model=getattr(session, "_model", None),
        max_iterations=getattr(session, "_max_iterations", 10),
        max_cost_usd=getattr(session, "_max_cost_usd", 10.0),
        status=status,
        goal_status=goal_status,
        extra=build_checkpoint_extra({}, session),
    )


__all__ = [
    "CHECKPOINT_VERSION",
    "RecoveryManager",
    "SessionCheckpoint",
    "create_checkpoint_from_session",
]
