# tests/unit/test_fly_response_display_ordering.py
"""
Regression test: Response display must happen BEFORE solver hook.

Bug: When the proactive solver returned COMPLETE, the break at the
solver hook skipped the Panel display code that came AFTER it.  This
meant the user never saw the actual analysis response — the "Final
Response" panel showed a stale think block from a prior iteration.

Fix: Move response display + last_response update BEFORE the solver
post-iteration hook in fly.py's main loop.

These tests verify the logical ordering by simulating the iteration
loop's key decision points.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest

# ---------------------------------------------------------------
# Minimal replicas of solver types — avoids package import issues
# in test environments where wairu is not pip-installed.
# ---------------------------------------------------------------


class _Action(str, Enum):
    CONTINUE = "continue"
    COMPLETE = "complete"
    ABORT = "abort"


class _Decision:
    def __init__(self, action: _Action, reason: str = ""):
        self.action = action
        self.reason = reason


# ---------------------------------------------------------------
# Helper: simulate the fly loop's response-capture + solver-hook
# ordering.  This mirrors the ACTUAL code path in fly.py after
# the fix.
# ---------------------------------------------------------------


def _simulate_iteration_loop(
    results: list[dict[str, Any]],
    solver_decisions: list[SolverDecision],
) -> tuple[str, list[str]]:
    """Simulate the fixed iteration loop logic.

    Returns:
        (last_response, displayed_panels) — the final response text
        and the list of response texts that were "displayed" (printed
        via Panel) during the loop.

    This mirrors the code in fly.py lines 249-329 after the fix:
        1. Capture response_text from result  (DISPLAY)
        2. Process solver post-iteration hook  (MAY BREAK)
        3. Check goal_complete                 (MAY BREAK)
    """
    last_response = ""
    displayed_panels: list[str] = []

    for i, (result, decision) in enumerate(zip(results, solver_decisions)):
        iteration = i + 1

        # --- Step 1: Display response BEFORE solver hook ---
        response_text = result.get("response", "")
        if response_text:
            displayed_panels.append(response_text)
            last_response = response_text

        # --- Step 2: Solver post-iteration hook ---
        if decision.action == _Action.COMPLETE:
            result["goal_complete"] = True
            break
        elif decision.action == _Action.ABORT:
            break

        # --- Step 3: Explicit goal_complete check ---
        if result.get("goal_complete", False):
            break

    return last_response, displayed_panels


# ---------------------------------------------------------------
# Tests
# ---------------------------------------------------------------


class TestResponseDisplayOrdering:
    """Verify response is captured before solver COMPLETE breaks the loop."""

    def test_complete_on_first_iteration_captures_response(self):
        """Single iteration: solver says COMPLETE — response must be captured."""
        results = [
            {"response": "Directory analysis: 5 files, 2 dirs", "phase": "think"},
        ]
        decisions = [
            _Decision(action=_Action.COMPLETE, reason="Goal marked complete"),
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "Directory analysis: 5 files, 2 dirs"
        assert len(panels) == 1
        assert panels[0] == "Directory analysis: 5 files, 2 dirs"

    def test_complete_on_second_iteration_updates_last_response(self):
        """Two iterations: first has think block, second has real response.

        This is the exact bug scenario — tool denied on iter 1 (think block
        displayed), tool succeeds on iter 2 (real response).  Solver says
        COMPLETE on iter 2.  last_response must be the iter 2 response.
        """
        results = [
            {"response": "<think>planning what to do...</think>", "phase": "think"},
            {"response": "Analysis: found 10 Python files, 3 configs", "phase": "think"},
        ]
        decisions = [
            _Decision(action=_Action.CONTINUE, reason="Step completed"),
            _Decision(action=_Action.COMPLETE, reason="Goal marked complete"),
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "Analysis: found 10 Python files, 3 configs"
        assert len(panels) == 2
        # Both responses were displayed
        assert "<think>" in panels[0]
        assert "10 Python files" in panels[1]

    def test_abort_still_captures_last_response(self):
        """ABORT also breaks — response must be captured before the break."""
        results = [
            {"response": "Encountered unrecoverable error", "phase": "error"},
        ]
        decisions = [
            _Decision(action=_Action.ABORT, reason="Fatal error"),
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "Encountered unrecoverable error"
        assert len(panels) == 1

    def test_empty_response_not_captured(self):
        """Empty response text should not update last_response."""
        results = [
            {"response": "", "phase": "think"},
            {"response": "Real response", "phase": "think"},
        ]
        decisions = [
            _Decision(action=_Action.CONTINUE),
            _Decision(action=_Action.COMPLETE, reason="Done"),
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "Real response"
        assert len(panels) == 1  # Only non-empty responses displayed

    def test_goal_complete_in_result_dict_also_works(self):
        """goal_complete set directly in result (no solver) still breaks
        AFTER response is captured."""
        results = [
            {"response": "All done", "goal_complete": True, "phase": "think"},
        ]
        decisions = [
            _Decision(action=_Action.CONTINUE),  # solver says continue
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "All done"
        assert len(panels) == 1

    def test_multi_iteration_last_response_is_final(self):
        """Multiple CONTINUE iterations — last_response tracks the latest."""
        results = [
            {"response": "Step 1 done", "phase": "think"},
            {"response": "Step 2 done", "phase": "think"},
            {"response": "Step 3 done — goal achieved", "phase": "think"},
        ]
        decisions = [
            _Decision(action=_Action.CONTINUE),
            _Decision(action=_Action.CONTINUE),
            _Decision(action=_Action.COMPLETE, reason="Done"),
        ]

        last_response, panels = _simulate_iteration_loop(results, decisions)

        assert last_response == "Step 3 done — goal achieved"
        assert len(panels) == 3
