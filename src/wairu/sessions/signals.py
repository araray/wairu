"""Typed parsing for autonomous control signals."""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_GOAL_COMPLETE_RE = re.compile(r"(?<![A-Z0-9_])GOAL_COMPLETE(?![A-Z0-9_])", re.IGNORECASE)
_NEEDS_ESCALATION_RE = re.compile(
    r"(?<![A-Z0-9_])NEEDS_ESCALATION(?![A-Z0-9_])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ControlSignal:
    """Structured result from parsing an autonomous model response."""

    raw_text: str
    signal_text: str
    goal_complete: bool = False
    needs_escalation: bool = False
    escalation_message: str = ""


def strip_think_blocks(text: str | None) -> str:
    """Remove reasoning-model ``<think>`` blocks before signal detection."""
    return _THINK_RE.sub("", text or "").strip()


def parse_control_signal(text: str | None) -> ControlSignal:
    """Parse Wairu's autonomous control markers from visible model text."""
    raw_text = text or ""
    signal_text = strip_think_blocks(raw_text)
    goal_complete = bool(_GOAL_COMPLETE_RE.search(signal_text))
    escalation_match = _NEEDS_ESCALATION_RE.search(signal_text)

    escalation_message = ""
    if escalation_match:
        tail = signal_text[escalation_match.end() :].lstrip()
        if tail.startswith(":"):
            escalation_message = tail[1:].strip()

    return ControlSignal(
        raw_text=raw_text,
        signal_text=signal_text,
        goal_complete=goal_complete,
        needs_escalation=escalation_match is not None,
        escalation_message=escalation_message,
    )
