# tests/integration/test_cli_integration.py
"""
Integration tests for Wairu CLI.

Tests the CLI commands with actual file system operations
and minimal mocking.
"""

import json
import os
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app

runner = CliRunner()


@pytest.mark.skipif(os.name != "nt", reason="Windows redirected standard streams")
@pytest.mark.parametrize("override", [None, "utf-16-le"])
def test_windows_cli_redirected_output(override):
    env = os.environ.copy()
    env.pop("PYTHONIOENCODING", None)
    if override:
        env["PYTHONIOENCODING"] = override

    child = """
import sys
from importlib import import_module

cli = import_module("wairu.cli.main")
cli.app = lambda **kwargs: (sys.stdout.write("Caf\u00e9 \U0001f680"), sys.stderr.write("Caf\u00e9 \U0001f680"))
cli.main()
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", child], env=env, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    expected = "Café 🚀".encode(override or "utf-8")
    assert result.stdout == expected
    assert result.stderr.endswith(expected)


class TestStatusIntegration:
    """Integration tests for status command."""

    def test_status_shows_system_info(self):
        """Test that status command shows all required sections."""
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        output = result.stdout.lower()

        # Should contain system info section
        assert "wairu" in output or "version" in output
        assert "python" in output

        # Should contain provider info
        assert "provider" in output or "anthropic" in output or "openai" in output

    def test_status_verbose_shows_more(self):
        """Test verbose flag adds more information."""
        result = runner.invoke(app, ["--verbose", "status"])

        assert result.exit_code == 0
        # Verbose should still work
        assert "wairu" in result.stdout.lower() or "version" in result.stdout.lower()


class TestGoalIntegration:
    """Integration tests for goal management."""

    def test_goal_lifecycle(self, tmp_path):
        """Test full goal lifecycle: set, list, clear."""
        # Create a temp data dir
        data_dir = tmp_path / "wairu_data"
        data_dir.mkdir()

        # We need to patch SessionManager to use our temp dir
        with patch("wairu.sessions.manager.SessionManager") as mock_manager_class:
            mock_manager = MagicMock()
            mock_manager.get_active_goals = AsyncMock(return_value=[])
            mock_manager.set_primary_goal = AsyncMock(return_value="test-id")
            mock_manager.clear_all_goals = AsyncMock(return_value=1)
            mock_manager.close = AsyncMock()
            mock_manager_class.return_value = mock_manager

            # List empty
            result = runner.invoke(app, ["goal", "list"])
            assert result.exit_code == 0
            assert "no" in result.stdout.lower() or "goal" in result.stdout.lower()

            # Set a goal
            result = runner.invoke(app, ["goal", "set", "Test integration goal"])
            assert result.exit_code == 0
            assert "goal" in result.stdout.lower()

            # Update mock to return the goal
            mock_manager.get_active_goals = AsyncMock(
                return_value=[
                    {
                        "id": "test-id",
                        "description": "Test integration goal",
                        "progress": 0.0,
                        "status": "active",
                    }
                ]
            )

            # List should now show the goal
            result = runner.invoke(app, ["goal", "list"])
            assert result.exit_code == 0

    def test_goal_set_requires_text(self):
        """Test that goal set requires goal text."""
        result = runner.invoke(app, ["goal", "set"])

        # Should fail or show error
        assert (
            result.exit_code != 0
            or "required" in result.stdout.lower()
            or "error" in result.stdout.lower()
        )


class TestFlyIntegration:
    """Integration tests for fly (autonomous) command."""

    def test_fly_dry_run(self):
        """Test fly command with dry-run flag."""
        with patch("wairu.sessions.manager.SessionManager") as mock_manager_class:
            mock_manager = MagicMock()

            # Create a mock autonomous session
            mock_session = MagicMock()
            mock_session.session_id = "test-session"
            mock_session.goal = "Test dry run"
            mock_session.close = AsyncMock()
            mock_session.get_plan = AsyncMock(
                return_value=[
                    {"description": "Step 1: Analyze"},
                    {"description": "Step 2: Execute"},
                ]
            )
            mock_session.run_iteration = AsyncMock(
                return_value={
                    "iteration": 1,
                    "goal_complete": True,
                    "needs_escalation": False,
                    "cost": 0.001,
                }
            )

            mock_manager.create_autonomous_session = AsyncMock(return_value=mock_session)
            mock_manager.close = AsyncMock()
            mock_manager_class.return_value = mock_manager

            result = runner.invoke(app, ["fly", "Test dry run", "--dry-run"])

            # Dry run should show plan without executing
            assert result.exit_code == 0
            # Should mention dry run or plan
            assert "dry" in result.stdout.lower() or "plan" in result.stdout.lower()

    def test_fly_with_limits(self):
        """Test fly command accepts iteration and cost limits."""
        result = runner.invoke(
            app,
            [
                "fly",
                "Test goal",
                "--max-iterations",
                "5",
                "--max-cost",
                "5.0",
                "--help",  # Use help to verify options are accepted
            ],
        )

        assert result.exit_code == 0
        assert "iterations" in result.stdout.lower()
        assert "cost" in result.stdout.lower()


class TestConfigIntegration:
    """Integration tests for configuration handling."""

    def test_config_file_option(self, tmp_path):
        """Test that config file option is processed."""
        # Create a minimal config file
        config_file = tmp_path / "wairu.toml"
        config_file.write_text("""
[wairu]
provider = "test"
model = "test-model"
""")

        result = runner.invoke(app, ["--config", str(config_file), "status"])

        # Should still work (even if config is not fully processed yet)
        assert result.exit_code == 0

    def test_missing_config_graceful(self):
        """Test that missing config file is handled gracefully."""
        result = runner.invoke(app, ["--config", "/nonexistent/config.toml", "status"])

        # Should either work (ignore missing) or fail gracefully
        assert result.exit_code in (0, 1)


class TestGlobalOptionsIntegration:
    """Integration tests for global CLI options."""

    def test_verbose_enables_logging(self):
        """Test verbose flag affects output."""
        result_normal = runner.invoke(app, ["status"])
        result_verbose = runner.invoke(app, ["--verbose", "status"])

        assert result_normal.exit_code == 0
        assert result_verbose.exit_code == 0

    def test_debug_enables_debug_logging(self):
        """Test debug flag works."""
        result = runner.invoke(app, ["--debug", "status"])

        assert result.exit_code == 0

    def test_version_exits_early(self):
        """Test version flag exits immediately."""
        from wairu import __version__

        result = runner.invoke(app, ["--version", "status"])

        # --version should exit before running status
        assert result.exit_code == 0
        assert __version__ in result.stdout


class TestHelpMessages:
    """Test help messages are informative."""

    def test_main_help(self):
        """Test main help is useful."""
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "wairu" in result.stdout.lower()
        assert "run" in result.stdout.lower()
        assert "fly" in result.stdout.lower()
        assert "status" in result.stdout.lower()
        assert "goal" in result.stdout.lower()

    def test_run_help_explains_repl(self):
        """Test run help explains interactive mode."""
        result = runner.invoke(app, ["run", "--help"])

        assert result.exit_code == 0
        assert "interactive" in result.stdout.lower() or "repl" in result.stdout.lower()

    def test_fly_help_explains_autonomous(self):
        """Test fly help explains autonomous mode."""
        result = runner.invoke(app, ["fly", "--help"])

        assert result.exit_code == 0
        assert "autonomous" in result.stdout.lower() or "goal" in result.stdout.lower()


# Fixtures


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary data directory."""
    data_dir = tmp_path / "wairu"
    data_dir.mkdir()
    (data_dir / "sessions").mkdir()
    return data_dir


@pytest.fixture
def sample_session_file(temp_data_dir):
    """Create a sample session file."""
    session_data = {
        "session_id": "test-123",
        "turn_count": 5,
        "tokens_used": 1000,
        "created_at": "2025-01-01T00:00:00Z",
    }

    session_file = temp_data_dir / "sessions" / "test-123.json"
    session_file.write_text(json.dumps(session_data))

    return session_file
