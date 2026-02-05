"""
Unit tests for Wairu CLI module.

Tests the CLI entry point, command parsing, and basic functionality.
"""

import pytest
from typer.testing import CliRunner
from unittest.mock import AsyncMock, MagicMock, patch

from wairu import __version__
from wairu.cli.main import app


runner = CliRunner()


class TestCLIBasic:
    """Test basic CLI functionality."""
    
    def test_version_flag(self):
        """Test --version flag displays version."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.stdout
    
    def test_help_flag(self):
        """Test --help flag displays help."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "wairu" in result.stdout.lower()
        assert "interactive" in result.stdout.lower() or "run" in result.stdout.lower()
    
    def test_run_help(self):
        """Test run command help."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        assert "interactive" in result.stdout.lower() or "repl" in result.stdout.lower()
    
    def test_fly_help(self):
        """Test fly command help."""
        result = runner.invoke(app, ["fly", "--help"])
        assert result.exit_code == 0
        assert "autonomous" in result.stdout.lower() or "goal" in result.stdout.lower()
    
    def test_status_help(self):
        """Test status command help."""
        result = runner.invoke(app, ["status", "--help"])
        assert result.exit_code == 0
        assert "status" in result.stdout.lower()
    
    def test_goal_help(self):
        """Test goal command help."""
        result = runner.invoke(app, ["goal", "--help"])
        assert result.exit_code == 0
        assert "goal" in result.stdout.lower()


class TestStatusCommand:
    """Test status command functionality."""
    
    def test_status_basic(self):
        """Test basic status command execution."""
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        # Should display system info
        assert "wairu" in result.stdout.lower() or "version" in result.stdout.lower()
    
    def test_status_verbose(self):
        """Test verbose status command."""
        result = runner.invoke(app, ["status", "--verbose"])
        assert result.exit_code == 0


class TestGoalCommand:
    """Test goal command functionality."""
    
    @patch("wairu.sessions.manager.SessionManager")
    def test_goal_list_empty(self, mock_manager_class):
        """Test listing goals when none exist."""
        mock_manager = MagicMock()
        mock_manager.get_active_goals = AsyncMock(return_value=[])
        mock_manager.close = AsyncMock()
        mock_manager_class.return_value = mock_manager
        
        result = runner.invoke(app, ["goal", "list"])
        assert result.exit_code == 0
        # Should indicate no goals or show empty list
        assert "goal" in result.stdout.lower() or "no" in result.stdout.lower()
    
    @patch("wairu.sessions.manager.SessionManager")
    def test_goal_set(self, mock_manager_class):
        """Test setting a goal."""
        mock_manager = MagicMock()
        mock_manager.set_primary_goal = AsyncMock(return_value="test-goal-id")
        mock_manager.close = AsyncMock()
        mock_manager_class.return_value = mock_manager
        
        result = runner.invoke(app, ["goal", "set", "Test goal"])
        assert result.exit_code == 0
        # Should confirm goal was set
        assert "goal" in result.stdout.lower()


class TestRunCommand:
    """Test run command (interactive mode)."""
    
    @patch("wairu.cli.commands.run._run_interactive")
    def test_run_invokes_interactive(self, mock_run):
        """Test that run command invokes interactive mode."""
        mock_run.return_value = None
        
        # Note: This will try to run async code, which may fail in test context
        # We're mainly checking that the command is wired correctly
        result = runner.invoke(app, ["run", "--no-tui"], catch_exceptions=False)
        # In a real test, we'd mock the entire async chain


class TestFlyCommand:
    """Test fly command (autonomous mode)."""
    
    def test_fly_requires_goal(self):
        """Test that fly command requires a goal argument."""
        result = runner.invoke(app, ["fly"])
        # Should fail or show error about missing goal
        assert result.exit_code != 0 or "goal" in result.stdout.lower()
    
    def test_fly_with_goal_help(self):
        """Test fly command accepts goal argument."""
        result = runner.invoke(app, ["fly", "--help"])
        assert result.exit_code == 0
        assert "goal" in result.stdout.lower()


class TestCLIOptions:
    """Test CLI global options."""
    
    def test_config_option(self):
        """Test --config option is accepted."""
        result = runner.invoke(app, ["--config", "nonexistent.toml", "status"])
        # Should fail gracefully if config doesn't exist
        assert result.exit_code in (0, 1)
    
    def test_verbose_option(self):
        """Test --verbose option is accepted."""
        result = runner.invoke(app, ["--verbose", "status"])
        assert result.exit_code == 0
    
    def test_debug_option(self):
        """Test --debug option is accepted."""
        result = runner.invoke(app, ["--debug", "status"])
        assert result.exit_code == 0


# Fixtures

@pytest.fixture
def mock_session():
    """Create a mock REPL session."""
    session = MagicMock()
    session.session_id = "test-session"
    session.get_session_info.return_value = {
        "session_id": "test-session",
        "turn_count": 5,
        "tokens_used": 1000,
        "provider": "mock",
        "model": "mock-model",
    }
    return session
