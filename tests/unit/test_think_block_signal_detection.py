# tests/unit/test_think_block_signal_detection.py
"""
Tests for <think> block stripping in GOAL_COMPLETE / NEEDS_ESCALATION
signal detection.

These verify that control signals inside reasoning model <think> tags
do NOT trigger false-positive goal completion or escalation.
"""

import re

import pytest

# Mirror the regex from manager.py so we test the same pattern
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _detect_signals(response_text: str) -> dict:
    """Replicate the signal detection logic from manager.py."""
    signal_text = _THINK_RE.sub("", response_text).strip()
    goal_complete = "GOAL_COMPLETE" in signal_text.upper()
    needs_escalation = "NEEDS_ESCALATION" in signal_text.upper()
    return {
        "goal_complete": goal_complete,
        "needs_escalation": needs_escalation,
        "signal_text": signal_text,
    }


class TestThinkBlockSignalDetection:
    """Verify think-block stripping prevents false positives."""

    def test_goal_complete_outside_think_detected(self):
        text = "<think>I should analyze.</think>\nGOAL_COMPLETE"
        signals = _detect_signals(text)
        assert signals["goal_complete"] is True

    def test_goal_complete_inside_think_not_detected(self):
        """Control signal inside <think> must NOT trigger completion."""
        text = (
            "<think>The user wants me to say GOAL_COMPLETE when done. "
            "I'm not done yet.</think>\n"
            "I've started analyzing the directory structure."
        )
        signals = _detect_signals(text)
        assert signals["goal_complete"] is False

    def test_needs_escalation_inside_think_not_detected(self):
        text = (
            "<think>If I get stuck I should say NEEDS_ESCALATION. "
            "Let me try first.</think>\n"
            "Running analysis now."
        )
        signals = _detect_signals(text)
        assert signals["needs_escalation"] is False

    def test_signal_outside_think_with_reasoning(self):
        """Signal outside think block is detected even with think content."""
        text = (
            "<think>Let me reason about this task. "
            "After checking everything, the goal is achieved.</think>\n"
            "GOAL_COMPLETE"
        )
        signals = _detect_signals(text)
        assert signals["goal_complete"] is True

    def test_no_think_blocks_at_all(self):
        """Normal response without think blocks works as before."""
        text = "I've completed all steps. GOAL_COMPLETE"
        signals = _detect_signals(text)
        assert signals["goal_complete"] is True

    def test_multiple_think_blocks(self):
        """Multiple think blocks are all stripped."""
        text = (
            "<think>First thought with GOAL_COMPLETE mention</think>\n"
            "Working...\n"
            "<think>Second thought also says GOAL_COMPLETE</think>\n"
            "Still working on step 3."
        )
        signals = _detect_signals(text)
        assert signals["goal_complete"] is False

    def test_empty_after_stripping(self):
        """If the entire response is a think block, no signals detected."""
        text = "<think>GOAL_COMPLETE — wait, I need to verify.</think>"
        signals = _detect_signals(text)
        assert signals["goal_complete"] is False
        assert signals["signal_text"] == ""

    def test_escalation_message_extraction(self):
        """NEEDS_ESCALATION message is extracted from stripped text."""
        text = (
            "<think>Mentioning NEEDS_ESCALATION in reasoning</think>\n"
            "NEEDS_ESCALATION: Cannot access the database"
        )
        signals = _detect_signals(text)
        assert signals["needs_escalation"] is True
        # Verify the stripped text has the message
        parts = signals["signal_text"].split("NEEDS_ESCALATION:", 1)
        assert len(parts) == 2
        assert "database" in parts[1]

    def test_case_insensitive_after_strip(self):
        """Detection is case-insensitive on stripped text."""
        text = "<think>goal_complete inside</think>\ngoal_complete outside"
        signals = _detect_signals(text)
        assert signals["goal_complete"] is True
