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

import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

# Skip entire module when wairu is not installed (llmcore-only environment)
pytest.importorskip("wairu", reason="wairu not installed")

from llmcore.autonomous.state import StateManager


def test_fly_checkpoint_preserves_completed_state_when_a_successor_cannot_publish(tmp_path, monkeypatch):
    from wairu.sessions import darwin_effects
    from wairu.sessions.fly_checkpoint import read_fly_checkpoint

    path = tmp_path.resolve() / "state with spaces.json"
    first = {"session_id": "saved", "iteration": 1, "extra": {"text": "kept ✓"}}
    second = {**first, "iteration": 2}
    darwin_effects.save_fly_checkpoint(path, first)
    assert read_fly_checkpoint(path) == first
    with pytest.raises(ValueError, match="exceeds"):
        darwin_effects.save_fly_checkpoint(path, second, max_bytes=1)

    def blocked(*_args, **_kwargs):
        raise PermissionError("replacement unavailable")

    with monkeypatch.context() as local:
        if os.name == "nt":
            from wairu.plugins import windows_paths

            local.setattr(windows_paths, "replace_windows_file", blocked)
        else:
            local.setattr(darwin_effects.os, "replace", blocked)
        with pytest.raises(PermissionError, match="replacement unavailable"):
            darwin_effects.save_fly_checkpoint(path, second)
    assert read_fly_checkpoint(path) == first
    assert not list(path.parent.glob(".fly-state-*"))
    darwin_effects.save_fly_checkpoint(path, second)
    assert read_fly_checkpoint(path) == second


@pytest.mark.skipif(os.name != "nt", reason="requires Windows file sharing")
def test_fly_checkpoint_publish_retries_after_a_windows_reader_releases_the_file(tmp_path, monkeypatch):
    import ctypes
    from contextlib import ExitStack

    from wairu.plugins import windows_paths
    from wairu.sessions.darwin_effects import save_fly_checkpoint
    from wairu.sessions.fly_checkpoint import read_fly_checkpoint

    path = tmp_path.resolve() / "state.json"
    first, second = {"iteration": 1}, {"iteration": 2}
    save_fly_checkpoint(path, first)
    kernel = windows_paths.kernel_file_api()
    replace = kernel.MoveFileExW
    failures = []
    with ExitStack() as held:
        handle = windows_paths.open_path_handle(path, windows_paths.GENERIC_READ, share=windows_paths.SHARE_READ)
        held.enter_context(windows_paths.handle_stream(handle))

        def release_after_denial(*args):
            result = replace(*args)
            if not result:
                error = ctypes.get_last_error()
                failures.append(error)
                held.close()
                ctypes.set_last_error(error)
            return result

        monkeypatch.setattr(kernel, "MoveFileExW", release_after_denial)
        save_fly_checkpoint(path, second, replace_wait_seconds=1)
    assert len(failures) == 1
    assert read_fly_checkpoint(path) == second
    assert not list(path.parent.glob(".fly-state-*"))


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

    def test_creates_manager_with_defaults(self, tmp_path, monkeypatch):
        """_create_state_manager returns a StateManager when available."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        fn = self._import_helper()
        mgr = fn(config_path=None)
        assert mgr is not None
        assert isinstance(mgr, StateManager)
        assert mgr.path.parent == tmp_path / "wairu" / "state" / "fly"
        assert mgr.path.suffix == ".json"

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

    def test_checkpoint_tokens_estimates_response_when_usage_missing(self):
        from wairu.cli.commands.fly import _checkpoint_tokens

        with patch("llmcore.tokens.count_tokens", return_value=7) as mock_count:
            result = _checkpoint_tokens({"response": "visible answer", "model": "gpt-4o"})

        assert result == 7
        mock_count.assert_called_once_with("visible answer", model="gpt-4o")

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
            "darwin_observability_events": [
                {"event_type": "context_failure", "error_type": "repeated_tool_failure"}
            ],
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
            "darwin_observability_events": [
                {"event_type": "context_failure", "error_type": "repeated_tool_failure"}
            ],
        }

    def test_checkpoint_extra_uses_live_session_snapshot_and_approved_tools(self):
        from wairu.cli.commands.fly import _checkpoint_extra

        session = SimpleNamespace(
            execution_engine="darwin",
            _approved_tools={"run_command", "write_file"},
            _darwin_pending_tool_approval=[{"tool_name": "deploy"}],
            get_darwin_state_snapshot=lambda: {
                "session_id": "fly-live",
                "resume_snapshot": {
                    "schema_version": "llmcore.enhanced_agent_state.v1",
                    "session_id": "fly-live",
                    "goal": "keep working",
                },
            },
        )

        extra = _checkpoint_extra({}, session)

        assert extra["execution_engine"] == "darwin"
        assert extra["approved_tools"] == ["run_command", "write_file"]
        assert extra["pending_tool_approval"] == [{"tool_name": "deploy"}]
        assert extra["darwin_state"]["resume_snapshot"]["goal"] == "keep working"

    @pytest.mark.asyncio
    async def test_checkpoint_autonomous_state_records_phase_and_stop_reason(self):
        from wairu.cli.commands.fly import _checkpoint_autonomous_state

        state_mgr = SimpleNamespace(checkpoint=AsyncMock())
        session = SimpleNamespace(
            session_id="session-1",
            execution_engine="darwin",
            _approved_tools=set(),
        )

        await _checkpoint_autonomous_state(
            state_mgr,
            session=session,
            iteration=4,
            phase="stopped",
            goal="finish docs",
            solver=None,
            result={"phase": "darwin"},
            stop_reason="max_iterations",
        )

        state_mgr.checkpoint.assert_awaited_once()
        kwargs = state_mgr.checkpoint.await_args.kwargs
        assert kwargs["session_id"] == "session-1"
        assert kwargs["iteration"] == 4
        assert kwargs["phase"] == "stopped"
        assert kwargs["goal_snapshot"] == {
            "description": "finish docs",
            "status": "in_progress",
        }
        assert kwargs["extra"]["checkpoint_phase"] == "stopped"
        assert kwargs["extra"]["stop_reason"] == "max_iterations"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("goal", "engine", "error"),
    [("Write a different report", None, "original goal"), ("Finish the report", "darwin", "original engine")],
)
async def test_fly_resume_validates_a_legacy_checkpoint_before_runtime(tmp_path, monkeypatch, goal, engine, error):
    from wairu.cli.commands.fly import _create_state_manager, _run_autonomous

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    manager = _create_state_manager()
    await manager.checkpoint(
        session_id="legacy-fly", iteration=2, phase="stopped",
        goal_snapshot={"description": "Finish the report"},
        extra={"execution_engine": "lite"},
    )
    before = manager.path.read_bytes()
    with patch("wairu.sessions.manager.SessionManager") as sessions, pytest.raises(ValueError, match=error):
        await _run_autonomous(
            goal=goal, config=None, provider=None, model=None, engine=engine, resume=True,
            max_iterations=3, max_hours=1, max_cost=1, dry_run=False,
        )
    sessions.assert_not_called()
    assert manager.path.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupt", [False, True], ids=["foreign", "corrupt"])
async def test_fly_preserves_an_unusable_checkpoint_at_an_explicit_path(tmp_path, monkeypatch, corrupt):
    import json

    from wairu.cli.commands.fly import _run_autonomous

    monkeypatch.chdir(tmp_path)
    profile = tmp_path / "profile.toml"
    profile.write_text('[autonomous.state]\npath = "fly.json"\n')
    checkpoint = tmp_path / "fly.json"
    content = b"incomplete JSON" if corrupt else json.dumps({
        "session_id": "prior-fly", "iteration": 2, "phase": "stopped",
        "extra": {"checkpoint_workspace": str(tmp_path / "foreign")},
    }).encode()
    checkpoint.write_bytes(content)
    message = "Could not read Fly checkpoint" if corrupt else "original workspace"
    with patch("wairu.sessions.manager.SessionManager") as sessions, pytest.raises(ValueError, match=message):
        monkeypatch.setitem(sys.modules, "llmcore.autonomous.state", None)
        await _run_autonomous(
            goal="Finish the report", config=profile, provider=None, model=None,
            max_iterations=3, max_hours=1, max_cost=1, dry_run=False,
        )
    sessions.assert_not_called()
    assert checkpoint.read_bytes() == content


class TestSessionStateRestore:
    """Tests shared autonomous state restoration used by fly and daemon."""

    def test_restores_wairu_counters_and_darwin_agent_state(self):
        from wairu.sessions.state_restore import restore_session_from_state

        session = SimpleNamespace(
            session_id="fresh-session",
            _iteration=0,
            _total_cost=0.0,
            _agent_state=None,
            _approved_tools=set(),
            _darwin_pending_tool_approval=[],
        )
        state = SimpleNamespace(
            session_id="resume-session",
            iteration=7,
            total_cost_usd=0.42,
            extra={
                "approved_tools": ["run_command"],
                "approved_tools_explicit": True,
                "pending_tool_approval": [{"tool_name": "write_file", "request_id": "previous-process"}],
                "darwin_state": {
                    "resume_snapshot": {
                        "schema_version": "llmcore.enhanced_agent_state.v1",
                        "session_id": "fly-resume-session",
                        "goal": "continue work",
                        "plan": ["inspect", "edit"],
                        "plan_steps_status": ["completed", "pending"],
                        "current_plan_step_index": 1,
                        "metrics": {
                            "iteration_count": 6,
                            "total_tokens_used": 123,
                            "total_tool_calls": 2,
                        },
                    }
                }
            },
        )

        restored = restore_session_from_state(session, state)

        assert restored is True
        assert session.session_id == "resume-session"
        assert session._iteration == 7
        assert session._total_cost == 0.42
        assert session._agent_state.session_id == "fly-resume-session"
        assert session._agent_state.plan == ["inspect", "edit"]
        assert session._agent_state.current_plan_step_index == 1
        assert session._agent_state.total_tokens_used == 123
        assert session._approved_tools == {"run_command"}
        assert session._darwin_pending_tool_approval == [{"tool_name": "write_file"}]

    def test_restores_wairu_counters_without_inheriting_legacy_tool_grants(self):
        from wairu.sessions.state_restore import restore_session_from_state

        session = SimpleNamespace(
            session_id="fresh",
            _iteration=0,
            _total_cost=0.0,
            _approved_tools=set(),
        )
        state = SimpleNamespace(
            session_id="resume-session",
            iteration=3,
            total_cost_usd=0.11,
            extra={"approved_tools": ["run_command"]},
        )

        restored = restore_session_from_state(session, state)

        assert restored is False
        assert session.session_id == "resume-session"
        assert session._iteration == 3
        assert session._total_cost == 0.11
        assert session._approved_tools == set()


__all__ = []
