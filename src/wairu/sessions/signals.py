"""Typed parsing for autonomous control signals.

THE single source of truth for wairu's control tokens (W1, control-token
coherence): the token CONSTANTS below are passed into the wairu-core spells
as conjure variables (``goal_complete_token=GOAL_COMPLETE`` …) and the
:func:`token_regex` factory builds every detector — so the prompts that
*instruct* the tokens and the regexes that *parse* them cannot drift apart.
All four parser sites consume this module: :func:`parse_control_signal`
(fly), ``repl.session.clean_assistant_text``, ``subagents`` worker
completion, and the proactive solvers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: The control tokens wairu's autonomous prompts instruct models to emit.
GOAL_COMPLETE = "GOAL_COMPLETE"
NEEDS_ESCALATION = "NEEDS_ESCALATION"
NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
WORKER_ESCALATED = "subagent requested escalation"

#: Boundary class for token detection — the STRICTER historical variant
#: (letters, digits, underscore): "xGOAL_COMPLETE"/"goal_completeness" never
#: match. (This module previously used [A-Z0-9_]; the REPL used [A-Za-z0-9_].)
_BOUNDARY = "A-Za-z0-9_"


def token_regex(token: str) -> re.Pattern[str]:
    """Compile the canonical boundary-guarded, case-insensitive token detector."""
    return re.compile(
        rf"(?<![{_BOUNDARY}]){re.escape(token)}(?![{_BOUNDARY}])", re.IGNORECASE
    )


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_GOAL_COMPLETE_RE = token_regex(GOAL_COMPLETE)
_NEEDS_ESCALATION_RE = token_regex(NEEDS_ESCALATION)
_WORKER_COMPLETE_RE = re.compile(rf"(?<!\S){re.escape(GOAL_COMPLETE)}\Z", re.IGNORECASE)
_WORKER_ESCALATION_RE = re.compile(
    rf"(?:\A|\n|(?<=[.!?])[ \t]+)[ \t]*{re.escape(NEEDS_ESCALATION)}"
    r"(?:[ \t]*:[ \t]*(?P<reason>[^\r\n]+))?\Z",
    re.IGNORECASE,
)
_TOOL_LIMIT_ESCALATION_RE = re.compile(
    r"^(?:(?:the )?tool[- ]round limit (?:was |has been )?reached(?:[.!](?:\s|$)|\s*[-–—:]\s*| before\b|$)"
    r"|not applicable(?:[.!]?$|\s*[-–—:]\s*(?:"
    r"this is (?:a|the) tool[- ]round cutoff,\s*not a blocker\b|"
    r"[^.!?]*\bcan (?:be (?:executed|completed|finished)|continue|proceed)"
    r" in (?:a|the) next (?:iteration|turn)[.!]?$))"
    r"|(?:none|no blocker)(?:[.!]?$|\s*[-–—:]\s*(?:"
    r"this is (?:a|the) tool[- ]round cutoff,\s*not a blocker\b|"
    r"resolvable in (?:a|the) next iteration\b)))",
    re.IGNORECASE,
)
_FILE_EDIT_ACCESS_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:I\s+)?need\s+file[- ]edit(?:ing)?\s+access(?=\s*(?:[.!?]|\bto\b|$))",
    re.IGNORECASE,
)
_HOSTED_LIMIT_ESCALATION_RE = re.compile(
    r"^(?:the )?(?:step budget|iteration (?:budget|limit)|(?:native )?tool (?:attempt )?(?:budget|limit))"
    r" (?:was |has been )?(?:exhausted|reached)(?: before\b|\s*[.\-–—:]|\s*$)",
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


def strip_worker_control_tokens(text: str | None) -> str:
    """Keep the visible part of an incomplete worker reply."""
    return _NEEDS_ESCALATION_RE.sub("", _GOAL_COMPLETE_RE.sub("", strip_think_blocks(text))).strip()


def worker_escalation(text: str | None) -> str | None:
    """Return the final worker escalation reason, or None for ordinary prose."""
    match = _WORKER_ESCALATION_RE.search(strip_think_blocks(text))
    return (match["reason"] or "").strip() if match else None


def worker_completion(text: str | None) -> str | None:
    """Return the worker report only when the visible answer ends with the completion token."""
    visible = strip_think_blocks(text)
    match = _WORKER_COMPLETE_RE.search(visible)
    if not match or _WORKER_ESCALATION_RE.search(visible):
        return None
    return visible[:match.start()].rstrip()


def worker_can_continue_after_tool_limit(reason: str) -> bool:
    """Accept a cutoff report or an explicit denial of a blocker after a recorded cutoff."""
    return not reason or _TOOL_LIMIT_ESCALATION_RE.match(reason) is not None


def worker_can_continue_after_hosted_limit(text: str, *, allow_unmarked: bool = False) -> bool:
    """Classify the report after the engine independently confirms its limit."""
    reason = worker_escalation(text)
    if reason is None:
        return allow_unmarked and worker_completion(text) is None
    return bool(reason and (worker_can_continue_after_tool_limit(reason) or _HOSTED_LIMIT_ESCALATION_RE.match(reason)))


def worker_requested_file_edit_access(reason: str) -> bool:
    """Identify a missing-editor claim from a worker's final escalation."""
    return _FILE_EDIT_ACCESS_RE.search(reason) is not None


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
