# src/wairu/sessions/export.py
"""
Session Export

Serializes session history and autonomous session state to
Markdown, JSON, or plain text for archival, review, and sharing.

Supports exporting:
    - Autonomous session transcripts (iteration history).
    - Session checkpoints (from RecoveryManager).
    - Solver state and plan details.
    - P-01 federated event envelopes in JSON transcript data.

Usage::

    from wairu.sessions.export import SessionExporter, ExportFormat

    exporter = SessionExporter()
    markdown = exporter.export_autonomous(session, format=ExportFormat.MARKDOWN)
    exporter.export_to_file(session, path="session.md")
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from llmcore.tokens import count_tokens

logger = logging.getLogger(__name__)


class ExportFormat(str, Enum):
    """Supported export formats."""

    MARKDOWN = "markdown"
    JSON = "json"
    TEXT = "text"


@dataclass
class IterationRecord:
    """Record of a single autonomous iteration.

    Attributes:
        iteration: 1-based iteration number.
        phase: Cognitive cycle phase.
        response: LLM response text (may be None for errors).
        cost: Cost in USD for this iteration.
        tokens: Total tokens used.
        goal_complete: Whether the goal was marked complete.
        needs_escalation: Whether escalation was requested.
        escalation_message: Escalation message if any.
        solver_action: Solver decision action if a solver was active.
        solver_reason: Solver decision reason.
        timestamp: When this iteration occurred.
        tools_executed: List of tool execution results (name, args, output).
    """

    iteration: int
    phase: str = ""
    response: Optional[str] = None
    cost: float = 0.0
    tokens: int = 0
    goal_complete: bool = False
    needs_escalation: bool = False
    escalation_message: str = ""
    solver_action: str = ""
    solver_reason: str = ""
    timestamp: Optional[str] = None
    tools_executed: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_result(cls, result: dict[str, Any], **overrides: Any) -> "IterationRecord":
        """Create from an iteration result dict.

        Args:
            result: Dict from AutonomousSession.run_iteration().
            **overrides: Additional/override fields.

        Returns:
            IterationRecord.
        """
        tokens = overrides["tokens"] if "tokens" in overrides else _iteration_token_count(result)
        values = {
            "iteration": result.get("iteration", 0),
            "phase": result.get("phase", ""),
            "response": result.get("response"),
            "cost": result.get("cost", 0.0),
            "tokens": tokens,
            "goal_complete": result.get("goal_complete", False),
            "needs_escalation": result.get("needs_escalation", False),
            "escalation_message": result.get("escalation_message", ""),
            "tools_executed": result.get("tools_executed") or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        values.update(overrides)
        return cls(**values)


@dataclass
class SessionTranscript:
    """Complete transcript of an autonomous session.

    Attributes:
        session_id: Unique session identifier.
        goal: The primary goal.
        provider: LLM provider used.
        model: Model used.
        max_iterations: Configured iteration limit.
        max_cost_usd: Configured cost limit.
        iterations: List of iteration records.
        total_cost: Accumulated total cost.
        total_tokens: Accumulated total tokens.
        started_at: Session start time.
        ended_at: Session end time.
        final_status: How the session ended (completed, aborted, etc.).
        solver_mode: Active solver mode (if any).
        solver_status: Final solver status dict.
        federated_events: P-01 event envelopes derived from iteration results.
    """

    session_id: str
    goal: str
    provider: str = ""
    model: str = ""
    max_iterations: int = 0
    max_cost_usd: float = 0.0
    iterations: list[IterationRecord] = field(default_factory=list)
    total_cost: float = 0.0
    total_tokens: int = 0
    started_at: str = ""
    ended_at: str = ""
    final_status: str = ""
    solver_mode: str = ""
    solver_status: dict[str, Any] = field(default_factory=dict)
    federated_events: list[dict[str, Any]] = field(default_factory=list)

    def add_iteration(self, record: IterationRecord) -> None:
        """Append an iteration record and update totals.

        Args:
            record: The iteration record to add.
        """
        self.iterations.append(record)
        self.total_cost += record.cost
        self.total_tokens += record.tokens


class SessionExporter:
    """Exports session data to various formats.

    Stateless utility — each export call is independent.
    """

    def export_transcript(
        self,
        transcript: SessionTranscript,
        fmt: ExportFormat = ExportFormat.MARKDOWN,
    ) -> str:
        """Export a session transcript to the specified format.

        Args:
            transcript: The session transcript to export.
            fmt: Output format.

        Returns:
            Formatted string.

        Raises:
            ValueError: If format is unsupported.
        """
        if fmt == ExportFormat.MARKDOWN:
            return self._to_markdown(transcript)
        elif fmt == ExportFormat.JSON:
            return self._to_json(transcript)
        elif fmt == ExportFormat.TEXT:
            return self._to_text(transcript)
        else:
            raise ValueError(f"Unsupported export format: {fmt}")

    def export_to_file(
        self,
        transcript: SessionTranscript,
        path: str | Path,
        fmt: ExportFormat | None = None,
    ) -> Path:
        """Export a transcript to a file.

        If ``fmt`` is None, the format is inferred from the file extension:
            - ``.md`` → MARKDOWN
            - ``.json`` → JSON
            - ``.txt`` → TEXT

        Args:
            transcript: The session transcript.
            path: Output file path.
            fmt: Export format (auto-detected if None).

        Returns:
            The resolved output Path.
        """
        path = Path(path)

        if fmt is None:
            ext_map = {
                ".md": ExportFormat.MARKDOWN,
                ".json": ExportFormat.JSON,
                ".txt": ExportFormat.TEXT,
            }
            fmt = ext_map.get(path.suffix.lower(), ExportFormat.MARKDOWN)

        content = self.export_transcript(transcript, fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        logger.info("Session exported to %s (%s)", path, fmt.value)
        return path

    # ------------------------------------------------------------------
    # Format implementations
    # ------------------------------------------------------------------

    def _to_markdown(self, t: SessionTranscript) -> str:
        """Render transcript as Markdown."""
        lines: list[str] = []

        # Header
        lines.append(f"# Session: {t.session_id}")
        lines.append("")
        lines.append(f"**Goal:** {t.goal}")
        lines.append("")

        # Metadata table
        lines.append("| Property | Value |")
        lines.append("|----------|-------|")
        if t.provider:
            lines.append(f"| Provider | {t.provider} |")
        if t.model:
            lines.append(f"| Model | {t.model} |")
        lines.append(f"| Max Iterations | {t.max_iterations} |")
        lines.append(f"| Max Cost | ${t.max_cost_usd:.2f} |")
        lines.append(f"| Total Cost | ${t.total_cost:.4f} |")
        lines.append(f"| Total Tokens | {t.total_tokens:,} |")
        if t.started_at:
            lines.append(f"| Started | {t.started_at} |")
        if t.ended_at:
            lines.append(f"| Ended | {t.ended_at} |")
        if t.final_status:
            lines.append(f"| Status | {t.final_status} |")
        if t.solver_mode:
            lines.append(f"| Solver | {t.solver_mode} |")
        lines.append("")

        # Iterations
        lines.append("## Iterations")
        lines.append("")

        for rec in t.iterations:
            status_emoji = "✓" if rec.goal_complete else ("⚠" if rec.needs_escalation else "→")
            lines.append(f"### {status_emoji} Iteration {rec.iteration}")
            lines.append("")
            lines.append(f"- **Phase:** {rec.phase}")
            if rec.cost > 0:
                lines.append(f"- **Cost:** ${rec.cost:.4f}")
            if rec.tokens > 0:
                lines.append(f"- **Tokens:** {rec.tokens:,}")
            if rec.solver_action:
                lines.append(f"- **Solver:** {rec.solver_action} — {rec.solver_reason}")
            if rec.timestamp:
                lines.append(f"- **Time:** {rec.timestamp}")
            lines.append("")

            if rec.response:
                lines.append("```")
                lines.append(rec.response.strip())
                lines.append("```")
                lines.append("")

            if rec.tools_executed:
                for tool_rec in rec.tools_executed:
                    tool_name = tool_rec.get("tool_name", "unknown")
                    success = tool_rec.get("success", False)
                    result_val = tool_rec.get("result")
                    error = tool_rec.get("error")
                    status = "✓" if success else "✗"
                    lines.append(f"#### {status} Tool: `{tool_name}`")
                    lines.append("")
                    if success and result_val is not None:
                        result_str = (
                            result_val
                            if isinstance(result_val, str)
                            else json.dumps(result_val, indent=2, default=str)
                        )
                        lines.append("```")
                        lines.append(result_str.strip())
                        lines.append("```")
                    elif error:
                        lines.append(f"> **Error:** {error}")
                    lines.append("")

            if rec.needs_escalation and rec.escalation_message:
                lines.append(f"> **Escalation:** {rec.escalation_message}")
                lines.append("")

        # Solver status (if available)
        if t.solver_status:
            lines.append("## Solver Status")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(t.solver_status, indent=2, default=str))
            lines.append("```")
            lines.append("")

        return "\n".join(lines)

    def _to_json(self, t: SessionTranscript) -> str:
        """Render transcript as JSON."""
        data = asdict(t)
        return json.dumps(data, indent=2, default=str)

    def _to_text(self, t: SessionTranscript) -> str:
        """Render transcript as plain text."""
        lines: list[str] = []

        lines.append(f"Session: {t.session_id}")
        lines.append(f"Goal: {t.goal}")
        lines.append(f"Provider: {t.provider or 'N/A'}")
        lines.append(f"Model: {t.model or 'N/A'}")
        lines.append(f"Status: {t.final_status or 'N/A'}")
        lines.append(f"Cost: ${t.total_cost:.4f}")
        lines.append(f"Tokens: {t.total_tokens:,}")
        lines.append("")
        lines.append("=" * 60)

        for rec in t.iterations:
            lines.append("")
            lines.append(f"--- Iteration {rec.iteration} [{rec.phase}] ---")
            if rec.response:
                lines.append(rec.response.strip())
            else:
                lines.append("(no response)")
            for tool_rec in rec.tools_executed:
                tool_name = tool_rec.get("tool_name", "unknown")
                success = tool_rec.get("success", False)
                result_val = tool_rec.get("result")
                error = tool_rec.get("error")
                tag = "OK" if success else "FAIL"
                lines.append(f"  [{tag}] {tool_name}")
                if success and result_val is not None:
                    out = result_val if isinstance(result_val, str) else str(result_val)
                    lines.append(out.strip())
                elif error:
                    lines.append(f"  ERROR: {error}")
            if rec.needs_escalation:
                lines.append(f"ESCALATION: {rec.escalation_message}")
            if rec.goal_complete:
                lines.append("GOAL COMPLETE")

        lines.append("")
        lines.append("=" * 60)
        lines.append(f"End of session ({len(t.iterations)} iterations)")

        return "\n".join(lines)


def create_transcript_from_session(
    session: Any,
    iterations: list[dict[str, Any]] | None = None,
) -> SessionTranscript:
    """Create a SessionTranscript from an AutonomousSession.

    Extracts metadata via getattr (loose coupling — no import required).

    Args:
        session: An AutonomousSession instance.
        iterations: Optional pre-collected list of iteration result dicts.

    Returns:
        SessionTranscript populated with session metadata.
    """
    transcript = SessionTranscript(
        session_id=getattr(session, "session_id", "unknown"),
        goal=getattr(session, "goal", ""),
        provider=getattr(session, "provider", "") or "",
        model=getattr(session, "model", "") or "",
        max_iterations=getattr(session, "max_iterations", 0),
        max_cost_usd=getattr(session, "max_cost_usd", 0.0),
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    if iterations:
        for result in iterations:
            record = IterationRecord.from_result(
                result,
                tokens=_iteration_token_count(result, model=transcript.model or None),
            )
            transcript.add_iteration(record)
            transcript.federated_events.extend(
                _federated_events_for_iteration(result, transcript.session_id)
            )

    return transcript


def _federated_events_for_iteration(
    result: dict[str, Any],
    session_id: str,
) -> list[dict[str, Any]]:
    """Return P-01 envelopes for a transcript iteration result."""
    try:
        from wairu.federation import federate_session_result

        events = federate_session_result(
            result,
            session_id=session_id,
            execution_id=result.get("execution_id"),
            correlation_id=result.get("correlation_id"),
        )
        return [event.to_dict() for event in events]
    except Exception as exc:
        logger.debug("Federated transcript event export skipped: %s", exc)
        return []


def _iteration_token_count(result: dict[str, Any], model: str | None = None) -> int:
    """Return usage tokens, falling back to LLMCore response-token estimation."""
    usage_tokens = _usage_token_count(result)
    if usage_tokens > 0:
        return usage_tokens
    response = result.get("response")
    if response:
        return count_tokens(str(response), model=model or _string_value(result.get("model")))
    return usage_tokens


def _usage_token_count(result: dict[str, Any]) -> int:
    for key in ("tokens_used", "tokens"):
        if key in result and result[key] is not None:
            return _int_or_zero(result[key])
    return 0


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _string_value(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


__all__ = [
    "ExportFormat",
    "IterationRecord",
    "SessionExporter",
    "SessionTranscript",
    "create_transcript_from_session",
]
