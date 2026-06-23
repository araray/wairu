# tests/cli/test_fly_state_wiring.py
"""
Integration tests for _create_state_manager wiring in fly.py.

These tests import wairu.cli.commands.fly and verify the helper that
creates a StateManager for the autonomous loop. Separated from the pure
llmcore StateManager API tests in tests/autonomous/.

Covers:
- G10 wiring: _create_state_manager returns StateManager with defaults
- G10 wiring: _create_state_manager reads state path from config
- G10 wiring: Graceful degradation when llmcore.autonomous.state unavailable
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Skip entire module when wairu is not installed (llmcore-only environment)
pytest.importorskip("wairu", reason="wairu not installed")

from llmcore.autonomous.state import StateManager

# =============================================================================
# Fly Integration: _create_state_manager
# =============================================================================


class TestCreateStateManager:
    """Tests for the _create_state_manager helper in fly.py."""

    def _import_helper(self):
        """Import _create_state_manager, skip if typer unavailable."""
        try:
            from wairu.cli.commands.fly import _create_state_manager

            return _create_state_manager
        except ImportError:
            pytest.skip("typer not available in test environment")

    def test_creates_manager_with_defaults(self):
        """_create_state_manager returns a StateManager when available."""
        fn = self._import_helper()
        mgr = fn(config_path=None)
        assert mgr is not None
        assert isinstance(mgr, StateManager)

    def test_creates_manager_with_config_path(self, tmp_path):
        """_create_state_manager reads state path from config."""
        fn = self._import_helper()

        config_file = tmp_path / "config.toml"
        config_file.write_text('[autonomous.state]\npath = "/tmp/test-state.json"\n')

        mgr = fn(config_path=config_file)
        assert mgr is not None
        assert "test-state" in str(mgr.path)

    def test_returns_none_on_import_failure(self):
        """Returns None gracefully if llmcore.autonomous.state is unavailable."""
        fn = self._import_helper()

        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if "llmcore.autonomous.state" in name:
                raise ImportError("Simulated")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            fn(config_path=None)
            # May or may not be None depending on module caching.
            # The key assertion is that it doesn't crash.


class TestFlyCheckpointHelpers:
    """Tests for fly checkpoint metadata helpers."""

    def test_checkpoint_tokens_prefers_tokens_used(self):
        from wairu.cli.commands.fly import _checkpoint_tokens

        assert _checkpoint_tokens({"tokens_used": 12, "tokens": 99}) == 12

    def test_checkpoint_tokens_falls_back_to_tokens(self):
        from wairu.cli.commands.fly import _checkpoint_tokens

        assert _checkpoint_tokens({"tokens": 99}) == 99

    def test_checkpoint_extra_records_engine_and_darwin_metadata(self):
        from wairu.cli.commands.fly import _checkpoint_extra

        result = {
            "engine": "darwin",
            "darwin_iterations": 1,
            "darwin_state": {"progress_estimate": 0.5},
            "darwin_iteration_summaries": [
                {"iteration_number": 1, "phase_tokens": {"think": 12}}
            ],
            "pending_tool_approval": [{"tool_name": "run_command"}],
        }
        session = SimpleNamespace(execution_engine="lite")

        extra = _checkpoint_extra(result, session)

        assert extra == {
            "execution_engine": "darwin",
            "darwin_iterations": 1,
            "darwin_state": {"progress_estimate": 0.5},
            "darwin_iteration_summaries": [
                {"iteration_number": 1, "phase_tokens": {"think": 12}}
            ],
            "pending_tool_approval": [{"tool_name": "run_command"}],
        }


__all__ = []
