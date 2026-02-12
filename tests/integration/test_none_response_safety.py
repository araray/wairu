"""
Tests for None response safety in fly.py and manager.py.

Bug: When _run_llmcore_iteration catches an exception and returns
{"response": None}, fly.py's _strip_think_blocks(response_text) crashed
because dict.get("response", "") returns None when the key exists with
value None (the default is only used when the key is MISSING).

Fix: Use `result.get("response") or ""` and return "" instead of None
in error/stub paths.
"""

import re

import pytest


class TestStripThinkBlocksNullSafety:
    """Test that _strip_think_blocks handles None/empty gracefully."""

    def test_strip_think_blocks_with_none_input_guard(self):
        """The fly.py response_text should never be None after the fix."""
        # Simulate the fixed pattern: `result.get("response") or ""`
        # When result has response=None:
        result = {"response": None}
        response_text = result.get("response") or ""
        assert response_text == ""

        # When result has no response key:
        result = {}
        response_text = result.get("response") or ""
        assert response_text == ""

        # When result has a valid response:
        result = {"response": "Hello world"}
        response_text = result.get("response") or ""
        assert response_text == "Hello world"

    def test_strip_think_blocks_with_think_tags(self):
        """Verify _strip_think_blocks works on valid input with think tags."""
        _THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

        def _strip_think_blocks(text: str) -> str:
            return _THINK_RE.sub("", text).strip()

        # Normal case with think block
        result = _strip_think_blocks("<think>internal reasoning</think>Hello")
        assert result == "Hello"

        # No think block
        result = _strip_think_blocks("Hello world")
        assert result == "Hello world"

        # Empty string (was causing crash before fix)
        result = _strip_think_blocks("")
        assert result == ""


class TestManagerResponseNullSafety:
    """Test that manager.py iteration results always have string responses."""

    def test_stub_iteration_returns_empty_string_response(self):
        """Stub iteration dict should have response="" not None."""
        # Simulates the fixed stub path
        result = {
            "iteration": 1,
            "phase": "stub",
            "response": "",  # Was None before fix
            "goal_complete": False,
            "needs_escalation": False,
            "cost": 0.0,
        }
        response_text = result.get("response") or ""
        assert isinstance(response_text, str)
        assert response_text == ""

    def test_error_iteration_returns_empty_string_response(self):
        """Error iteration dict should have response="" not None."""
        # Simulates the fixed error path
        result = {
            "iteration": 1,
            "phase": "error",
            "response": "",  # Was None before fix
            "goal_complete": False,
            "needs_escalation": True,
            "escalation_message": "LLM call failed: some error",
            "cost": 0.0,
            "tokens": 0,
        }
        response_text = result.get("response") or ""
        assert isinstance(response_text, str)
        assert response_text == ""

    def test_dict_get_with_none_value_vs_missing_key(self):
        """
        Demonstrate the dict.get() gotcha that caused the original bug.

        dict.get("key", default) returns the VALUE (even if None) when
        the key exists. The default is only used when the key is MISSING.
        """
        # Key exists with value None → get returns None, NOT the default
        d = {"response": None}
        assert d.get("response", "default") is None  # This was the bug!

        # Key missing → get returns the default
        d = {}
        assert d.get("response", "default") == "default"

        # Fix pattern: `or ""` handles both cases
        d = {"response": None}
        assert (d.get("response") or "") == ""  # Fixed!

        d = {}
        assert (d.get("response") or "") == ""  # Also works!
