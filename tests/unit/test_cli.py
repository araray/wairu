# tests/unit/test_cli.py
"""
Unit tests for Wairu CLI module.

Tests the CLI entry point, command parsing, and basic functionality.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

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

    def test_turn_list_keeps_json_when_the_diagnostic_log_is_unavailable(self, tmp_path, monkeypatch):
        data = tmp_path / "data"
        logs = data / "wairu" / "logs"
        logs.parent.mkdir(parents=True)
        logs.write_text("existing file", encoding="utf-8")
        monkeypatch.setenv("XDG_DATA_HOME", str(data))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("WAIRU_CONFIG", raising=False)

        result = runner.invoke(app, ["turn", "list"])

        assert result.exit_code == 0, result.output
        assert result.stdout.strip() == "[]"
        assert "could not open the Wairu diagnostic log" in result.stderr
        assert logs.read_text(encoding="utf-8") == "existing file"

    def test_help_flag(self):
        """Test --help flag displays help."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "wairu" in result.stdout.lower()
        assert "interactive" in result.stdout.lower() or "run" in result.stdout.lower()

    def test_root_help_does_not_initialize_unrelated_command_modules(self):
        result = subprocess.run(
            [sys.executable, "-c", """
import sys

from typer.testing import CliRunner

from wairu.cli import app, commands

result = CliRunner().invoke(app, ['--help'])
assert result.exit_code == 0, result.output
for command in ('artifact', 'fly', 'persona', 'turn', 'workflow'):
    assert command in result.stdout, command
for module in ('grimoire', 'wairu.cli.commands.fly', 'wairu.cli.commands.run', 'wairu.host.artifact_access'):
    assert module not in sys.modules, module
assert 'fly_command' in dir(commands)
from wairu.cli.commands import fly_command
from wairu.cli.commands.fly import fly_command as implementation
assert fly_command is implementation
"""],
            capture_output=True, text=True, timeout=45,
        )
        assert result.returncode == 0, result.stderr

    def test_run_help(self):
        """Test run command help."""
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0
        assert "interactive" in result.stdout.lower() or "repl" in result.stdout.lower()

    def test_qualified_model_keeps_adapter_namespace_and_tags(self, monkeypatch):
        from wairu.repl.route_picker import parse_launch_model

        monkeypatch.setattr("wairu.credentials.configured_providers", lambda session, **kwargs: {
            "openrouter": {}, "ollama": {},
        })
        assert parse_launch_model(None, None, "openrouter:team/model") == ("openrouter", "team/model", True)
        assert parse_launch_model(None, None, "openrouter/team/model") == ("openrouter", "team/model", True)
        assert parse_launch_model(None, None, "ollama/llama3:8b") == ("ollama", "llama3:8b", True)
        assert parse_launch_model(None, None, "team/model") == (None, "team/model", False)
        assert parse_launch_model(None, "ollama", "llama3:8b") == ("ollama", "llama3:8b", False)
        assert parse_launch_model(None, "openrouter", "ollama/model") == ("openrouter", "ollama/model", False)
        with pytest.raises(ValueError, match="different provider instances"):
            parse_launch_model(None, "ollama", "openrouter:team/model")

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

    @pytest.mark.parametrize(("flags", "engine", "recorded"), [
        (["--provider", "fixture", "--model", "team/model"], "lite", True),
        (["--route", "deep"], "lite", True),
        (["--provider", "fixture", "--model", "team/model", "--key-from-dotenv", "keys.env", "CHOSEN_KEY"], "lite", True),
        (["run", "--provider", "fixture", "--model", "team/model", "--key-from-dotenv", "keys.env", "CHOSEN_KEY"], "lite", True),
        (["run", "--no-tui", "--budget", "workspace"], "lite", True),
        (["run", "--no-tui", "--no-record-turns"], "lite", False),
        (["run", "--no-tui", "--engine", "darwin"], "darwin", True),
        (["run", "--no-tui", "--engine", "darwin", "--no-record-turns"], "darwin", False),
    ])
    def test_next_entry_point_selects_recording_and_honors_flags(self, tmp_path, monkeypatch, flags, engine, recorded):
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)
        if "--route" in flags:
            from wairu.repl.route_picker import RouteChoice
            from wairu.repl.startup_route import StartupRoute

            selected = StartupRoute(RouteChoice("fixture", "team/model", "max"), "a" * 64)
            monkeypatch.setattr("wairu.repl.startup_route.read_named_launch_route", lambda *_: selected)
        profile = tmp_path / "profile.toml"
        profile.write_text('[wairu.interactive]\nrecord_turns=false\ntui=true\ntui_backend="textual"\n')

        result = runner.invoke(app, ["--config", str(profile), *flags], obj={"next_profile": True},
                               catch_exceptions=False)

        assert result.exit_code == 0, result.output
        run.assert_awaited_once()
        options = run.await_args.kwargs
        assert options["next_profile"] is True
        assert options["engine"] == engine and options.get("record_turns", False) is recorded
        assert not options.get("launch_avui") and not options.get("launch_textual")
        if "--provider" in flags:
            assert (options["provider"], options["model"]) == ("fixture", "team/model")
        if "--route" in flags:
            assert options["named_launch_route"] == selected
        if "--budget" in flags:
            assert options["budget"] == "workspace"
        if "--key-from-dotenv" in flags:
            assert options["key_from_dotenv"] == (Path("keys.env"), "CHOSEN_KEY")
            assert options["provider_keys"].isolated_launch

    def test_next_entry_point_falls_back_to_classic_when_avui_is_unavailable(self, monkeypatch, capsys):
        from wairu.cli.commands.run import run_command

        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)
        monkeypatch.setitem(sys.modules, "wairu.tui.avui_app", None)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

        run_command(early_config={}, next_profile=True)

        run.assert_awaited_once()
        assert run.await_args.kwargs["record_turns"] is True
        assert not run.await_args.kwargs.get("launch_avui")
        assert "Opening the classic terminal" in capsys.readouterr().out

    @pytest.mark.parametrize(("setting", "flags", "recorded"), [
        ("false", [], False),
        ("true", [], True),
        ("true", ["run", "--no-tui", "--budget", "workspace"], True),
        ("true", ["run", "--no-tui", "--no-record-turns"], False),
        ("false", ["run", "--record-turns"], True),
        ('"true"', [], False),
    ])
    def test_interactive_recording_precedence(self, tmp_path, monkeypatch, setting, flags, recorded):
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)
        profile = tmp_path / "profile.toml"
        profile.write_text(f"[wairu.interactive]\nrecord_turns={setting}\n")

        result = runner.invoke(app, ["--config", str(profile), *flags], catch_exceptions=False)

        assert result.exit_code == 0, result.output
        run.assert_awaited_once()
        assert not run.await_args.kwargs.get("next_profile")
        assert run.await_args.kwargs.get("record_turns", False) is recorded
        if "--budget" in flags:
            assert run.await_args.kwargs["budget"] == "workspace"

    def test_profile_recording_accepts_tracing_and_explicit_opt_out_rejects_resume(self, tmp_path, monkeypatch):
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)
        profile = tmp_path / "profile.toml"
        profile.write_text("[wairu.interactive]\nrecord_turns=true\n")
        command = ["--config", str(profile), "run"]

        result = runner.invoke(app, [*command, "--trace-dir", str(tmp_path)])

        assert result.exit_code == 0, (result.output, result.exception)
        run.assert_awaited_once()
        assert run.await_args.kwargs["trace_dir"] == tmp_path
        result = runner.invoke(app, [*command, "--no-record-turns", "--resume-turn", "existing"])
        assert result.exit_code == 2 and "--no-record-turns conflicts with --resume-turn" in result.output
        run.assert_awaited_once()

    @pytest.mark.parametrize("subcommand", [[], ["run"]])
    def test_continue_selects_the_latest_recorded_parent_in_this_workspace(self, tmp_path, monkeypatch, subcommand):
        from tests.unit.test_session_history import add_turn
        from wairu.sessions.journal import default_journal

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        journal = default_journal()
        workspace = str(tmp_path.resolve())
        add_turn(journal, "older", "Older", "Previous reply", workspace=workspace)
        pending = add_turn(journal, "pending", "Current request", workspace=workspace)
        add_turn(journal, "foreign", "Foreign request", workspace=str(tmp_path / "other"))
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)

        result = runner.invoke(app, [*subcommand, "--continue"], catch_exceptions=False)

        assert result.exit_code == 0, result.output
        run.assert_awaited_once()
        options = run.await_args.kwargs
        assert (options["session_id"], options["resume_turn"]) == ("pending", pending)
        assert options["engine"] == "lite" and options["record_turns"] is True

    def test_continue_in_an_empty_workspace_stops_before_launch(self, tmp_path, monkeypatch):
        from wairu.sessions.journal import default_journal

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)

        result = runner.invoke(app, ["--continue"])

        assert result.exit_code == 1 and "No recorded conversations in this workspace" in str(result.exception)
        run.assert_not_awaited()
        assert not default_journal().path.exists()

    @pytest.mark.parametrize("flags", [["--resume"], ["--session"], ["-S"], ["run", "--resume"]])
    def test_resume_selects_the_exact_pending_conversation(self, tmp_path, monkeypatch, flags):
        from tests.unit.test_session_history import add_turn
        from wairu.sessions.journal import default_journal

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        journal = default_journal()
        workspace = str(tmp_path.resolve())
        pending = add_turn(journal, "earlier", "Saved pending request", workspace=workspace)
        add_turn(journal, "newer", "Newer request", "Newer reply", workspace=workspace)
        add_turn(journal, "earlier", "Other checkout", workspace=str(tmp_path / "foreign"))
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)
        trace = ["--trace-dir", str(tmp_path)] if flags[0] == "run" else []

        result = runner.invoke(app, [*flags, "earlier", *trace], catch_exceptions=False)

        assert result.exit_code == 0, result.output
        run.assert_awaited_once()
        options = run.await_args.kwargs
        assert (options["session_id"], options["resume_turn"]) == ("earlier", pending)
        assert options["engine"] == "lite" and options["record_turns"] is True
        if trace:
            assert options["trace_dir"] == tmp_path

    def test_resume_rejects_session_ids_from_other_workspaces(self, tmp_path, monkeypatch):
        from tests.unit.test_session_history import add_turn
        from wairu.sessions.journal import default_journal

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        add_turn(default_journal(), "foreign", "Other checkout", workspace=str(tmp_path / "foreign"))
        run = AsyncMock(return_value=None)
        monkeypatch.setattr("wairu.cli.commands.run._run_interactive", run)

        result = runner.invoke(app, ["--resume", "foreign"])

        assert result.exit_code == 1 and "Unknown recorded session in this workspace" in str(result.exception)
        run.assert_not_awaited()

    @pytest.mark.parametrize(("flags", "message"), [
        (["--continue", "-p", "new task"], "Use wairu --continue on its own"),
        (["run", "--continue", "--session", "named"], "--continue conflicts with --session"),
        (["run", "--continue", "--no-record-turns"], "--continue requires recorded turns"),
        (["run", "--continue", "--model", "auto"], "Choose a direct model with --continue"),
        (["run", "--continue", "--persona", "deep"], "Omit persona and budget options"),
        (["--resume", "saved", "--continue"], "Use either --continue or --resume."),
        (["--resume", "saved", "-p", "new task"], "Use wairu --resume SESSION_ID on its own"),
        (["run", "--resume", "saved", "--session", "other"], "--resume conflicts with --session"),
        (["run", "--resume", "saved", "--no-record-turns"], "--resume requires recorded turns"),
    ])
    def test_resume_selectors_reject_overrides_incompatible_with_the_saved_turn(self, flags, message):
        result = runner.invoke(app, flags)

        assert result.exit_code != 0 and message in f"{result.output}\n{result.exception}"

    def test_resume_with_route_override_refuses_a_pending_turn(self, tmp_path, monkeypatch):
        from tests.unit.test_session_history import add_turn
        from wairu.sessions.journal import default_journal

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        pending = add_turn(default_journal(), "saved", "Admitted request", workspace=str(tmp_path.resolve()))
        build = AsyncMock()
        monkeypatch.setattr("wairu.repl.session.REPLSession._build_route_client", build)

        result = runner.invoke(app, ["run", "--resume", "saved", "--model", "deepseek:deepseek-v4-flash"])

        assert result.exit_code != 0 and f"Turn {pending} is pending" in str(result.exception)
        build.assert_not_awaited()

    def test_resume_with_route_override_preserves_the_budget_guard_of_a_fork(self, tmp_path, monkeypatch):
        from wairu.sessions.session_history import SessionSelection

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("wairu.sessions.session_history.select_session", lambda *_: SessionSelection("forked", None))
        monkeypatch.setattr("wairu.sessions.session_forks.read_rewind_guard", lambda *_: {"budget": "limited", "pool": None})
        build = AsyncMock()
        monkeypatch.setattr("wairu.repl.session.REPLSession._build_route_client", build)

        result = runner.invoke(app, ["--resume", "forked", "--model", "deepseek:deepseek-v4-flash"])

        assert result.exit_code != 0 and "branch uses its recorded budget" in str(result.exception)
        build.assert_not_awaited()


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
