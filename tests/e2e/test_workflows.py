"""
End-to-end tests for Wairu CLI.

These tests run the full CLI workflow including actual LLM interactions.
They require API keys and are skipped by default.

Run with: pytest tests/e2e/ -v --run-e2e
"""

import os
from unittest.mock import patch

import pytest

# Skip all e2e tests unless explicitly enabled
pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_E2E_TESTS"), reason="E2E tests disabled (set RUN_E2E_TESTS=1 to enable)"
)


class TestFullWorkflow:
    """End-to-end tests for complete workflows."""

    @pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
    def test_interactive_session_with_anthropic(self):
        """Test a full interactive session with Anthropic."""
        # TODO: Implement once llmcore provider integration is complete
        pass

    @pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
    def test_interactive_session_with_openai(self):
        """Test a full interactive session with OpenAI."""
        # TODO: Implement once llmcore provider integration is complete
        pass

    def test_autonomous_dry_run(self):
        """Test autonomous mode with dry-run flag."""
        # TODO: Implement
        pass


class TestGoalPersistence:
    """E2E tests for goal persistence across sessions."""

    def test_goal_persists_across_sessions(self, tmp_path):
        """Test that goals persist across CLI invocations."""
        # TODO: Implement
        pass


class TestSessionRecovery:
    """E2E tests for session recovery."""

    def test_session_restore(self, tmp_path):
        """Test that sessions can be saved and restored."""
        # TODO: Implement
        pass
